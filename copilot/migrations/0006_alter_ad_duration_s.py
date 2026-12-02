"""Make `duration_s` nullable and retire the 0 sentinel.

Altering the column is only half of it. Every still already in the table
holds 0, and a widened column that still contains zeros changes nothing
about the problem the widening was for: AVG() and MIN() would keep
averaging in a still image as a zero-second video. So the rows are
converted in the same migration, and 0 stops meaning "not applicable".

Reversible, because the previous shape is representable: going back
writes 0 where the value is NULL. That direction loses the distinction
between "no duration" and "zero seconds", which is the whole reason for
going forward, but a migration that cannot be rolled back on a database
holding real data is worse.
"""

from django.db import migrations, models


def zeros_to_null(apps, schema_editor):
    Ad = apps.get_model("copilot", "Ad")
    Ad.objects.filter(duration_s=0).update(duration_s=None)


def null_to_zeros(apps, schema_editor):
    Ad = apps.get_model("copilot", "Ad")
    Ad.objects.filter(duration_s__isnull=True).update(duration_s=0)


class Migration(migrations.Migration):

    dependencies = [
        ('copilot', '0005_modelcall'),
    ]

    operations = [
        migrations.AlterField(
            model_name='ad',
            name='duration_s',
            field=models.IntegerField(
                blank=True,
                help_text='Seconds. Set for moving formats only; NULL for stills.',
                null=True),
        ),
        migrations.RunPython(zeros_to_null, null_to_zeros),
    ]
