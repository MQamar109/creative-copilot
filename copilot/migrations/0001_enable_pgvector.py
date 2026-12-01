"""Enable the pgvector extension before any model needs a vector column.

Kept as its own migration so the extension is a visible, ordered step in
the schema history rather than something done by hand outside migrations.
"""

from django.db import migrations
from pgvector.django import VectorExtension


class Migration(migrations.Migration):
    initial = True
    dependencies: list = []
    operations = [VectorExtension()]
