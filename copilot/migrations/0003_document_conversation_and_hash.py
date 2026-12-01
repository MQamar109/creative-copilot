"""Scope documents to a conversation, and dedupe them by content hash.

Written by hand rather than generated, because both new columns are
non-nullable on a table that already exists. The generated version would
have demanded a default for each, and there is no sensible default for
"which chat does this document belong to".

The sequence below is the safe one for that situation:

  1. clear the documents table. Every row predates the idea that a document
     belongs to a chat, so there is no correct conversation to assign.
     Chunks go with them through the existing CASCADE.
  2. add content_hash with an empty default, then drop the default, so the
     column ends up exactly as models.py declares it.
  3. add the conversation key as nullable, then tighten it to NOT NULL.
     Two steps rather than one because a single step would need a default
     that cannot exist.
  4. add the unique constraint that makes "one copy of a file per chat" a
     database guarantee rather than a check in a view.
"""

import django.db.models.deletion
from django.db import migrations, models


def clear_documents(apps, schema_editor):
    """Remove pre-conversation documents. See step 1 above."""
    apps.get_model("copilot", "Document").objects.all().delete()


class Migration(migrations.Migration):

    dependencies = [
        ("copilot", "0002_initial"),
    ]

    operations = [
        migrations.RunPython(clear_documents, migrations.RunPython.noop),

        migrations.AddField(
            model_name="document",
            name="content_hash",
            field=models.CharField(
                db_index=True, default="", max_length=64,
                help_text="SHA-256 of the file bytes.",
            ),
            preserve_default=False,
        ),

        migrations.AddField(
            model_name="document",
            name="conversation",
            field=models.ForeignKey(
                null=True,
                on_delete=django.db.models.deletion.CASCADE,
                related_name="documents",
                to="copilot.conversation",
            ),
        ),
        migrations.AlterField(
            model_name="document",
            name="conversation",
            field=models.ForeignKey(
                on_delete=django.db.models.deletion.CASCADE,
                related_name="documents",
                to="copilot.conversation",
            ),
        ),

        migrations.AddConstraint(
            model_name="document",
            constraint=models.UniqueConstraint(
                fields=("conversation", "content_hash"),
                name="unique_document_per_conversation",
            ),
        ),
    ]
