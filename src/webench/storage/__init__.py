"""Where a run's inputs come from and its results go: a local folder or ``s3://<bucket>/<prefix>``.

A command fetches each dataset once at its start (every file checked against the dataset's manifest) and uploads its
output folder once at its end. Everything in between sees local paths only, and nothing else in webench knows about S3.
"""

from webench.storage.dataset import Dataset, DatasetFile, DatasetManifest, fetch_dataset
from webench.storage.files import read_file
from webench.storage.folder import fetch_folder
from webench.storage.results import upload_folder

__all__ = ["Dataset", "DatasetFile", "DatasetManifest", "fetch_dataset", "fetch_folder", "read_file", "upload_folder"]
