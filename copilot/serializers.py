"""Response shapes.

Serialisers describe what goes out, not what the tables look like.
`content_hash` and the on-disk path are deliberately absent: they are how
the server recognises a re-upload and where it keeps the bytes, and neither
is any of the client's business.
"""

from rest_framework import serializers

from copilot.models import Conversation, Document


class ConversationSerializer(serializers.ModelSerializer):
    document_count = serializers.IntegerField(source="documents.count", read_only=True)

    class Meta:
        model = Conversation
        fields = ["id", "title", "document_count", "created_at", "updated_at"]
        read_only_fields = ["id", "created_at", "updated_at"]


class DocumentSerializer(serializers.ModelSerializer):
    class Meta:
        model = Document
        fields = [
            "id", "conversation", "filename", "status", "error",
            "page_count", "chunk_count", "uploaded_at", "processed_at",
        ]
        # Everything except the file itself is set by the server. The client
        # uploads bytes; it does not get to claim a status or a page count.
        read_only_fields = fields
