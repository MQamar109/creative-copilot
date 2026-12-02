"""Database models.

Derived metrics -- ROAS, CTR, cost per purchase -- are deliberately NOT
stored. They are computed in SQL at query time (see agent/tools/ads.py),
so a number in an answer can never drift from the facts it came from.
Requirement 3 asks for numbers calculated from the data rather than
estimated, and the calculation living in one place is how that is kept
true.
"""

import uuid
from pathlib import Path

from django.conf import settings
from django.db import models
from django.db.models import F, Q
from pgvector.django import HnswIndex, VectorField


class Ad(models.Model):
    """One advertisement and its lifetime performance. Money is PKR."""

    ad_id = models.CharField(primary_key=True, max_length=32)
    ad_name = models.CharField(max_length=255)
    campaign = models.CharField(max_length=255, db_index=True)
    format = models.CharField(max_length=32)
    # NULL, not 0, where the format has no duration. An image is not a
    # zero-second video, and the difference is not cosmetic: AVG() and
    # MIN() ignore NULL but average in a 0, so "how long are our ads?"
    # over a mixed set returns a number dragged toward zero by every
    # still image in the table. The brief specifies this column as
    # "videos only" and a nullable integer is what that sentence means.
    duration_s = models.IntegerField(
        null=True, blank=True,
        help_text="Seconds. Set for moving formats only; NULL for stills.")
    hook = models.TextField(help_text="The first line spoken or shown.")
    cta = models.CharField(max_length=128)
    launched_on = models.DateField(db_index=True)

    spend = models.DecimalField(max_digits=14, decimal_places=2)
    impressions = models.BigIntegerField()
    clicks = models.BigIntegerField()
    purchases = models.BigIntegerField()
    revenue = models.DecimalField(max_digits=14, decimal_places=2)

    class Meta:
        db_table = "ads"
        ordering = ["-launched_on"]
        constraints = [
            # An ad cannot be clicked more often than it was seen, or bought
            # more often than it was clicked. The seed script derives its
            # numbers so this always holds; these constraints make it the
            # database's guarantee rather than the script's promise.
            models.CheckConstraint(
                check=Q(clicks__lte=F("impressions")), name="clicks_le_impressions"
            ),
            models.CheckConstraint(
                check=Q(purchases__lte=F("clicks")), name="purchases_le_clicks"
            ),
            models.CheckConstraint(check=Q(spend__gte=0), name="spend_non_negative"),
            models.CheckConstraint(check=Q(revenue__gte=0), name="revenue_non_negative"),
        ]

    def __str__(self) -> str:
        return f"{self.ad_id} {self.ad_name}"


class Document(models.Model):
    """An uploaded file, scoped to one chat, and the state of its processing.

    A document belongs to a conversation: what you upload in one chat is not
    visible in another, the way an attachment belongs to the thread you sent
    it in.

    `content_hash` is the SHA-256 of the file's bytes, not of its name and
    not of its extracted text. That gives the behaviour we want with one
    cheap value computed while the upload is still being read:

      * same name, edited content  -> different hash -> a new document
      * same content, renamed      -> same hash      -> rejected as duplicate
      * same file in another chat  -> allowed, because the constraint below
                                      is per conversation

    Hashing the extracted text instead would also catch a PDF re-saved with
    identical words but different bytes. It would cost an extraction to
    decide whether the extraction was needed, which is the wrong trade.
    """

    class Status(models.TextChoices):
        PROCESSING = "processing"
        READY = "ready"
        FAILED = "failed"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    # String reference because Conversation is declared further down.
    conversation = models.ForeignKey(
        "Conversation", on_delete=models.CASCADE, related_name="documents"
    )
    filename = models.CharField(max_length=512)
    content_hash = models.CharField(
        max_length=64, db_index=True, help_text="SHA-256 of the file bytes."
    )
    status = models.CharField(
        max_length=16, choices=Status.choices, default=Status.PROCESSING
    )
    error = models.TextField(blank=True, default="")
    page_count = models.IntegerField(null=True, blank=True)
    chunk_count = models.IntegerField(null=True, blank=True)
    uploaded_at = models.DateTimeField(auto_now_add=True)
    processed_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        db_table = "documents"
        ordering = ["-uploaded_at"]
        constraints = [
            # Enforced by the database, not by an `if` in the view: two
            # uploads arriving at once would both pass a Python check and
            # both insert. A constraint cannot be raced.
            models.UniqueConstraint(
                fields=["conversation", "content_hash"],
                name="unique_document_per_conversation",
            ),
        ]

    def file_path(self) -> Path:
        """Where the uploaded bytes live on disk.

        Named after the row's id, not the user's filename: two people
        uploading "report.pdf" must not overwrite each other, and a
        filename arriving over HTTP is not something to trust as a path.
        """
        return Path(settings.UPLOAD_DIR) / f"{self.id}{Path(self.filename).suffix.lower()}"

    def __str__(self) -> str:
        return f"{self.filename} ({self.status})"


class DocumentChunk(models.Model):
    """A slice of an uploaded document, with its embedding.

    `page` is carried through chunking so an answer can cite where in the
    document the information came from, which requirement 2 asks for.
    """

    document = models.ForeignKey(
        Document, on_delete=models.CASCADE, related_name="chunks"
    )
    chunk_index = models.IntegerField()
    page = models.IntegerField(null=True, blank=True)
    text = models.TextField()
    embedding = VectorField(dimensions=384)

    class Meta:
        db_table = "document_chunks"
        ordering = ["document_id", "chunk_index"]
        constraints = [
            models.UniqueConstraint(
                fields=["document", "chunk_index"], name="unique_chunk_per_document"
            )
        ]
        indexes = [
            # An honest note: at this project's scale this index does
            # nothing. A few hundred chunks are scanned faster than an
            # index can be consulted, and Postgres will usually ignore it.
            #
            # It is here because the shape of the problem changes at a few
            # hundred thousand chunks, and adding it then means building an
            # index over a live table. vector_cosine_ops matches the `<=>`
            # operator the search uses; an index built for a different
            # operator class would simply never be used.
            HnswIndex(
                name="document_chunks_embedding_hnsw",
                fields=["embedding"],
                m=16,
                ef_construction=64,
                opclasses=["vector_cosine_ops"],
            ),
        ]

    def __str__(self) -> str:
        return f"{self.document_id}#{self.chunk_index} p{self.page}"


class Conversation(models.Model):
    """A chat thread.

    LangGraph's checkpointer stores agent state keyed by thread_id, but
    offers no tidy way to list threads with titles. This table is that
    list, and its id IS the thread_id handed to LangGraph -- one
    identifier, not two.
    """

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    title = models.CharField(max_length=255, default="New conversation")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "conversations"
        ordering = ["-updated_at"]

    def __str__(self) -> str:
        return self.title


class ModelCall(models.Model):
    """One call to the language model, and what it cost.

    Written after every call. Two things depend on this table:

      * the README has to quote a cost per chat turn, and a measured
        average beats an estimate from a price list;
      * `MAX_SPEND_USD` is enforced by summing this column before each
        call, which is what stops a looping agent from quietly eating a
        prepaid balance.

    `conversation` is SET_NULL rather than CASCADE on purpose: deleting a
    chat must not erase the record of money that was already spent on it.
    """

    conversation = models.ForeignKey(
        Conversation, on_delete=models.SET_NULL, null=True, blank=True,
        related_name="model_calls",
    )
    model = models.CharField(max_length=64)
    input_tokens = models.IntegerField(default=0)
    output_tokens = models.IntegerField(default=0)
    cache_read_tokens = models.IntegerField(default=0)
    cache_write_tokens = models.IntegerField(default=0)
    # Eight decimal places because one Haiku call costs about $0.0008 and
    # rounding it to the cent would record every call as free.
    cost_usd = models.DecimalField(max_digits=12, decimal_places=8)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "model_calls"
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"{self.model} ${self.cost_usd:.6f}"
