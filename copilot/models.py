"""Database models.

Derived metrics -- ROAS, CTR, cost per purchase -- are deliberately NOT
stored. They are computed in SQL at query time (see agent/tools/ads.py),
so a number in an answer can never drift from the facts it came from.
Requirement 3 asks for numbers calculated from the data rather than
estimated, and the calculation living in one place is how that is kept
true.
"""

import uuid

from django.db import models
from django.db.models import F, Q
from pgvector.django import VectorField


class Ad(models.Model):
    """One advertisement and its lifetime performance. Money is PKR."""

    ad_id = models.CharField(primary_key=True, max_length=32)
    ad_name = models.CharField(max_length=255)
    campaign = models.CharField(max_length=255, db_index=True)
    format = models.CharField(max_length=32)
    duration_s = models.IntegerField(default=0, help_text="Videos only; 0 otherwise.")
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
    """An uploaded file and the state of its processing."""

    class Status(models.TextChoices):
        PROCESSING = "processing"
        READY = "ready"
        FAILED = "failed"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    filename = models.CharField(max_length=512)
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
