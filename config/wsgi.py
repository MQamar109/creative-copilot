import logging
import os

from django.core.wsgi import get_wsgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
application = get_wsgi_application()

# Ingestion runs on a thread pool inside this process, so at the moment the
# server starts there is no job running anywhere. Any document still marked
# "processing" belongs to a previous process that died mid-ingest -- nothing
# will ever finish it, and left alone the browser polls that row forever.
#
# Deliberately here and not in AppConfig.ready(): ready() also runs for
# every `manage.py` command and for the test suite, where this would sweep
# the developer's own database as a side effect of running the tests.
#
# Wrapped because a database that is briefly unreachable must not stop the
# server from booting. The age-based pass in the documents endpoint catches
# anything missed here.
try:
    from copilot.ingest.pipeline import release_stuck_documents

    release_stuck_documents(everything_in_flight=True)
except Exception:  # noqa: BLE001 - see above
    logging.getLogger(__name__).warning(
        "could not release interrupted uploads at start-up", exc_info=True)
