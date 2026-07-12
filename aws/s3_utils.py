"""
AWS S3 Utilities — Upload, download, and manage artifacts on Amazon S3.
========================================================================
Requires AWS credentials configured via environment variables or .env file.
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import setup_logger, MODELS_DIR, DATASET_PATH

logger = setup_logger("s3_utils")

# ── AWS Configuration ─────────────────────────────────────────────────────────
AWS_REGION = os.getenv("AWS_REGION", "ap-south-1")
S3_BUCKET = os.getenv("S3_BUCKET_NAME", "customer-intelligence-ml")


def get_s3_client():
    """
    Create and return a boto3 S3 client.

    Returns
    -------
    boto3.client
        Configured S3 client.

    Raises
    ------
    ImportError
        If boto3 is not installed.
    """
    try:
        import boto3
    except ImportError:
        raise ImportError("boto3 is required. Install with: pip install boto3")

    return boto3.client(
        "s3",
        region_name=AWS_REGION,
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    )


def upload_to_s3(file_path, bucket=None, key=None):
    """
    Upload a file to Amazon S3.

    Parameters
    ----------
    file_path : str or Path
        Local file path to upload.
    bucket : str, optional
        S3 bucket name. Defaults to S3_BUCKET.
    key : str, optional
        S3 object key. Defaults to filename.

    Returns
    -------
    str
        S3 URI of the uploaded object.
    """
    bucket = bucket or S3_BUCKET
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    key = key or file_path.name

    s3 = get_s3_client()
    s3.upload_file(str(file_path), bucket, key)

    s3_uri = f"s3://{bucket}/{key}"
    logger.info(f"✅ Uploaded {file_path.name} → {s3_uri}")

    return s3_uri


def download_from_s3(bucket=None, key=None, local_path=None):
    """
    Download a file from Amazon S3.

    Parameters
    ----------
    bucket : str, optional
        S3 bucket name.
    key : str
        S3 object key.
    local_path : str or Path, optional
        Local download path. Defaults to models/ directory.

    Returns
    -------
    Path
        Local path of downloaded file.
    """
    bucket = bucket or S3_BUCKET

    if local_path is None:
        local_path = MODELS_DIR / key

    local_path = Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)

    s3 = get_s3_client()
    s3.download_file(bucket, key, str(local_path))

    logger.info(f"✅ Downloaded s3://{bucket}/{key} → {local_path}")

    return local_path


def list_s3_objects(bucket=None, prefix=""):
    """
    List objects in an S3 bucket.

    Parameters
    ----------
    bucket : str, optional
    prefix : str
        Filter by key prefix.

    Returns
    -------
    list[dict]
        List of {Key, Size, LastModified} for each object.
    """
    bucket = bucket or S3_BUCKET
    s3 = get_s3_client()

    response = s3.list_objects_v2(Bucket=bucket, Prefix=prefix)

    objects = []
    for obj in response.get("Contents", []):
        objects.append({
            "Key": obj["Key"],
            "Size": obj["Size"],
            "LastModified": str(obj["LastModified"]),
        })

    logger.info(f"Listed {len(objects)} objects in s3://{bucket}/{prefix}")
    return objects


def upload_model_artifacts(bucket=None):
    """
    Upload all model artifacts from models/ directory to S3.

    Parameters
    ----------
    bucket : str, optional

    Returns
    -------
    list[str]
        List of S3 URIs for uploaded files.
    """
    bucket = bucket or S3_BUCKET
    uris = []

    for file_path in MODELS_DIR.glob("*"):
        if file_path.is_file():
            key = f"models/{file_path.name}"
            uri = upload_to_s3(file_path, bucket, key)
            uris.append(uri)

    logger.info(f"✅ Uploaded {len(uris)} model artifacts to s3://{bucket}/models/")
    return uris


def upload_dataset(bucket=None):
    """
    Upload the training dataset to S3.

    Parameters
    ----------
    bucket : str, optional

    Returns
    -------
    str
        S3 URI.
    """
    bucket = bucket or S3_BUCKET
    key = f"data/{DATASET_PATH.name}"
    return upload_to_s3(DATASET_PATH, bucket, key)


def download_model_artifacts(bucket=None):
    """
    Download all model artifacts from S3 to local models/ directory.

    Parameters
    ----------
    bucket : str, optional
    """
    bucket = bucket or S3_BUCKET
    objects = list_s3_objects(bucket, prefix="models/")

    for obj in objects:
        key = obj["Key"]
        filename = key.split("/")[-1]
        if filename:
            download_from_s3(bucket, key, MODELS_DIR / filename)

    logger.info(f"✅ Downloaded {len(objects)} model artifacts from S3.")


# ── CLI Interface ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="S3 Utilities for Customer Intelligence System")
    parser.add_argument("action", choices=["upload-models", "upload-data", "download-models", "list"],
                        help="Action to perform")
    parser.add_argument("--bucket", default=None, help="S3 bucket name")

    args = parser.parse_args()

    if args.action == "upload-models":
        upload_model_artifacts(args.bucket)
    elif args.action == "upload-data":
        upload_dataset(args.bucket)
    elif args.action == "download-models":
        download_model_artifacts(args.bucket)
    elif args.action == "list":
        objects = list_s3_objects(args.bucket)
        for obj in objects:
            print(f"  {obj['Key']:50s}  {obj['Size']:>10,} bytes  {obj['LastModified']}")
