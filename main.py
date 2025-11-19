#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "openai>=2.5.0",
#     "pandas>=2.3.3",
#     "google-cloud-storage>=3.4.1",
# ]
# ///

import os
import json
import logging
import base64
import argparse
import pandas as pd
from io import StringIO
from openai import OpenAI
from google.cloud import storage

# --- Configuration ---

# set your OpenAI API key (best practice is to use environment variables)
if "OPENAI_API_KEY" not in os.environ:
    print("Error: OPENAI_API_KEY environment variable not set.")
    exit(1)

GCS_BUCKET_NAME = "recon-2025"
FOLDERS = {"po": "PO/", "invoice": "Invoices/", "sample": "Sample/"}
CACHE_FILE = "extraction_cache.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler("reconciliation_audit.log"), logging.StreamHandler()],
)

# --- Schemas & Prompts ---

def get_schema_prompt(doc_type: str) -> str:
    """Returns the specific prompt and schema for the OpenAI call."""

    base_prompt = (
        "You are an expert accounts payable assistant. Analyze the provided document "
        "image and extract the following information. Respond ONLY with a valid "
        "JSON object matching the requested schema. If a value is not found, use null."
    )

    schemas = {
        "po": {
            "doc_type": "PO",
            "po_number": "string",
            "vendor_name": "string",
            "total_amount": "float",
            "line_items": [
                {"item_code": "string", "description": "string", "quantity": "int"}
            ],
        },
        "invoice": {
            "doc_type": "Invoice",
            "invoice_number": "string",
            "po_number": "string",
            "total_amount": "float",
            "line_items": [
                {"item_code": "string", "description": "string", "quantity": "int"}
            ],
        },
    }

    if doc_type not in schemas:
        raise ValueError(f"Invalid doc_type: {doc_type}")

    return f"{base_prompt}\n\nSchema:\n{json.dumps(schemas[doc_type], indent=2)}"


# --- Core Functions ---

def normalize_po_number(po_num: str) -> str:
    if pd.isna(po_num) or po_num is None:
        return ""

    po_str = str(po_num).strip().upper()

    # Remove common prefixes/suffixes for comparison
    # Keep the original if it has PO- prefix, otherwise add it
    if not po_str.startswith("PO-"):
        # Check if it's just a number
        if po_str.isdigit():
            po_str = f"PO-{po_str}"

    return po_str


def load_cache() -> dict:
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, 'r') as f:
                cache = json.load(f)
                logging.info(f"Loaded cache with {len(cache)} entries")
                return cache
        except Exception as e:
            logging.warning(f"Failed to load cache: {e}")
            return {}
    return {}


def save_cache(cache: dict) -> None:
    try:
        with open(CACHE_FILE, 'w') as f:
            json.dump(cache, f, indent=2)
        logging.info(f"Saved cache with {len(cache)} entries")
    except Exception as e:
        logging.error(f"Failed to save cache: {e}")


def get_file_cache_key(blob_name: str, blob_updated: str) -> str:
    return f"{blob_name}::{blob_updated}"


def extract_data_with_openai(
    client: OpenAI, file_bytes: bytes, mimetype: str, prompt: str
) -> dict | None:
    logging.info(f"Sending file (mimetype: {mimetype}) to OpenAI for parsing...")

    try:
        base64_image = base64.b64encode(file_bytes).decode("utf-8")

        response = client.chat.completions.create(
            model="gpt-5.1",
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mimetype};base64,{base64_image}"
                            },
                        },
                    ],
                }
            ],
            max_tokens=2048,
        )

        extracted_json = json.loads(response.choices[0].message.content)

        if "error" in extracted_json:
            logging.error(f"Extraction returned error: {extracted_json['error']}")
            return None

        doc_id = (
            extracted_json.get("po_number")
            or extracted_json.get("invoice_number")
            or extracted_json.get("delivery_note_id")
            or "Unknown"
        )
        logging.info(f"Successfully parsed data: {doc_id}")
        return extracted_json

    except json.JSONDecodeError as e:
        logging.error(f"Failed to parse JSON response: {e}")
        return None
    except Exception as e:
        logging.error(f"OpenAI parsing failed: {e}")
        return None


def process_csv_from_gcs(storage_client: storage.Client, folder_prefix: str) -> list[dict]:
    logging.info(f"Processing CSV files from {folder_prefix}...")
    bucket = storage_client.bucket(GCS_BUCKET_NAME)
    blobs = bucket.list_blobs(prefix=folder_prefix)

    # Load cache
    cache = load_cache()
    all_samples = []
    cache_updated = False

    for blob in blobs:
        if blob.name.endswith("/"):
            continue

        if not blob.name.lower().endswith(".csv"):
            logging.warning(f"Skipping non-CSV file: {blob.name}")
            continue

        logging.info(f"Found CSV file: {blob.name}")

        cache_key = get_file_cache_key(blob.name, str(blob.updated))

        if cache_key in cache:
            logging.info(f"Using cached data for {blob.name}")
            cached_records = cache[cache_key]
            all_samples.extend(cached_records)
            continue

        try:
            csv_content = blob.download_as_text()
            df = pd.read_csv(StringIO(csv_content))

            df.columns = df.columns.str.strip()

            logging.info(f"CSV columns: {df.columns.tolist()}")

            required_columns = ["PO Number", "Order ID"]

            missing_cols = [col for col in required_columns if col not in df.columns]
            if missing_cols:
                logging.error(f"Missing required columns in {blob.name}: {missing_cols}")
                continue

            file_records = []
            for _, row in df.iterrows():
                raw_po = row.get("PO Number", "")
                normalized_po = normalize_po_number(raw_po)

                sample_record = {
                    "doc_type": "Sample",
                    "delivery_note_id": str(row.get("Order ID", "")),
                    "po_number": normalized_po,
                    "po_number_raw": str(raw_po),
                    "source_file": f"gs://{GCS_BUCKET_NAME}/{blob.name}",
                    # Store original data for reference
                    "invoice_id": str(row.get("Invoice ID", "")),
                    "customer": str(row.get("Customer", "")),
                    "total_amount": row.get("Total Amount", None),
                    "order_date": str(row.get("Order Date", "")),
                    "delivery_date": str(row.get("Delivery Date", "")),
                }

                sample_record["line_items"] = [{
                    "item_code": str(row.get("Order ID", "")),
                    "quantity_shipped": 1
                }]

                file_records.append(sample_record)

            all_samples.extend(file_records)

            cache[cache_key] = file_records
            cache_updated = True

            logging.info(f"Processed and cached {len(df)} records from {blob.name}")

        except Exception as e:
            logging.error(f"Failed to process CSV {blob.name}: {e}")
            continue

    if cache_updated:
        save_cache(cache)

    return all_samples


def process_files_from_gcs(
    client: OpenAI, storage_client: storage.Client, folder_prefix: str, doc_type: str
) -> list[dict]:
    logging.info(f"Processing document type: {doc_type} from {folder_prefix}...")
    bucket = storage_client.bucket(GCS_BUCKET_NAME)
    blobs = bucket.list_blobs(prefix=folder_prefix)

    cache = load_cache()
    extracted_data = []
    cache_updated = False
    prompt = get_schema_prompt(doc_type)

    for blob in blobs:
        if blob.name.endswith("/"):
            continue

        logging.info(f"Found file: {blob.name}")

        cache_key = get_file_cache_key(blob.name, str(blob.updated))

        # Check if we have cached data for this file
        if cache_key in cache:
            logging.info(f"Using cached data for {blob.name}")
            cached_data = cache[cache_key]
            extracted_data.append(cached_data)
            continue

        # Not in cache, proceed with extraction
        file_bytes = blob.download_as_bytes()
        mimetype = blob.content_type

        if not mimetype:
            name_lower = blob.name.lower()
            if name_lower.endswith((".png", ".jpg", ".jpeg")):
                mimetype = "image/png"
            elif name_lower.endswith(".pdf"):
                mimetype = "application/pdf"
            else:
                logging.warning(f"Skipping {blob.name}, unknown content type.")
                continue

        data = extract_data_with_openai(client, file_bytes, mimetype, prompt)

        if data is not None:
            data["source_file"] = f"gs://{GCS_BUCKET_NAME}/{blob.name}"
            extracted_data.append(data)

            # Cache the successfully parsed data
            cache[cache_key] = data
            cache_updated = True
            logging.info(f"Cached extraction for {blob.name}")
        else:
            logging.warning(f"Skipping {blob.name} due to extraction failure")

    # Save cache if updated
    if cache_updated:
        save_cache(cache)

    return extracted_data


def safe_get_line_items(row: pd.Series, column_name: str) -> list:
    """Safely retrieve line_items list from a row, handling None/NaN."""
    items = row.get(column_name)
    if items is None or (isinstance(items, float) and pd.isna(items)):
        return []
    return items if isinstance(items, list) else []


def check_reconciliation(row: pd.Series, check_amounts: bool = True, check_quantities: bool = True) -> str:
    """Applies reconciliation logic to a merged DataFrame row.

    Args:
        row: DataFrame row to check
        check_amounts: If True, validate amount matching
        check_quantities: If True, validate quantity matching
    """

    errors = []

    # Check 1: Missing documents
    if pd.isna(row.get("doc_type_po")):
        errors.append("Missing Purchase Order")
    if pd.isna(row.get("doc_type_invoice")):
        errors.append("Missing Invoice")
    if pd.isna(row.get("doc_type_sample")):
        errors.append("Missing Sample/Delivery Note")

    if errors:
        return f"Failed: {'; '.join(errors)}"

    # Check 2: Amount mismatch (optional)
    if check_amounts:
        po_amount = row.get("total_amount_po")
        inv_amount = row.get("total_amount_invoice")

        if (
            po_amount is None
            or inv_amount is None
            or pd.isna(po_amount)
            or pd.isna(inv_amount)
        ):
            errors.append("Missing amount data")
        elif po_amount != inv_amount:
            errors.append(f"Amount Mismatch (PO: ${po_amount}, Invoice: ${inv_amount})")

    # Check 3: Line item quantities (optional)
    if check_quantities:
        po_items = safe_get_line_items(row, "line_items_po")
        inv_items = safe_get_line_items(row, "line_items_invoice")
        samp_items = safe_get_line_items(row, "line_items_sample")

        try:
            po_qty = sum(
                item.get("quantity", 0) for item in po_items if isinstance(item, dict)
            )
            inv_qty = sum(
                item.get("quantity", 0) for item in inv_items if isinstance(item, dict)
            )
            samp_qty = sum(
                item.get("quantity_shipped", 0)
                for item in samp_items
                if isinstance(item, dict)
            )

            if not (po_qty == inv_qty == samp_qty):
                errors.append(
                    f"Quantity Mismatch (PO: {po_qty}, Invoice: {inv_qty}, Sample: {samp_qty})"
                )
        except (TypeError, AttributeError) as e:
            logging.error(f"Error processing line items: {e}")
            errors.append("Line item processing error")

    return f"Failed: {'; '.join(errors)}" if errors else "Matched"


# --- Main Execution ---


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="3-Way Reconciliation: PO, Invoice, and Sample/Delivery documents",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full reconciliation (amounts + quantities)
  uv run 3_way.py

  # Check only amounts, skip quantity validation
  uv run 3_way.py --check-amounts --no-check-quantities

  # Check only quantities, skip amount validation
  uv run 3_way.py --no-check-amounts --check-quantities

  # Skip both (only check for missing documents)
  uv run 3_way.py --no-check-amounts --no-check-quantities
        """
    )

    parser.add_argument(
        "--check-amounts",
        dest="check_amounts",
        action="store_true",
        default=True,
        help="Validate that PO and Invoice amounts match (default: enabled)"
    )

    parser.add_argument(
        "--no-check-amounts",
        dest="check_amounts",
        action="store_false",
        help="Skip amount validation"
    )

    parser.add_argument(
        "--check-quantities",
        dest="check_quantities",
        action="store_true",
        default=True,
        help="Validate that line item quantities match across PO, Invoice, and Sample (default: enabled)"
    )

    parser.add_argument(
        "--no-check-quantities",
        dest="check_quantities",
        action="store_false",
        help="Skip quantity validation"
    )

    return parser.parse_args()


def main() -> None:
    """
    uv run 3_way.py [--check-amounts|--no-check-amounts] [--check-quantities|--no-check-quantities]
    """

    # Parse command line arguments
    args = parse_args()

    logging.info("--- Starting 3-Way Reconciliation Process ---")
    logging.info(f"Configuration:")
    logging.info(f"  - Check Amounts: {args.check_amounts}")
    logging.info(f"  - Check Quantities: {args.check_quantities}")

    # Initialize Clients
    openai_client = OpenAI()
    storage_client = storage.Client()

    # Extract Data from all sources
    po_data = process_files_from_gcs(openai_client, storage_client, FOLDERS["po"], "po")
    invoice_data = process_files_from_gcs(
        openai_client, storage_client, FOLDERS["invoice"], "invoice"
    )

    # Process CSV samples differently
    sample_data = process_csv_from_gcs(storage_client, FOLDERS["sample"])

    # Convert to DataFrames
    df_pos = pd.DataFrame(po_data) if po_data else pd.DataFrame()
    df_invoices = pd.DataFrame(invoice_data) if invoice_data else pd.DataFrame()
    df_samples = pd.DataFrame(sample_data) if sample_data else pd.DataFrame()

    logging.info(
        f"Extracted {len(df_pos)} POs, {len(df_invoices)} Invoices, {len(df_samples)} Samples."
    )

    if df_pos.empty or df_invoices.empty or df_samples.empty:
        logging.error(
            "One or more document types had no files or failed parsing. Exiting."
        )
        return

    # Validate po_number column exists
    for df, name in [
        (df_pos, "POs"),
        (df_invoices, "Invoices"),
        (df_samples, "Samples"),
    ]:
        if "po_number" not in df.columns:
            logging.error(f"Missing po_number column in {name}. Cannot reconcile.")
            return

    # Normalize PO numbers for consistent matching
    logging.info("Normalizing PO numbers for matching...")
    df_pos["po_number"] = df_pos["po_number"].apply(normalize_po_number)
    df_invoices["po_number"] = df_invoices["po_number"].apply(normalize_po_number)
    df_samples["po_number"] = df_samples["po_number"].apply(normalize_po_number)

    # Log unique PO numbers for debugging
    logging.info(f"Unique PO numbers - POs: {sorted(df_pos['po_number'].unique())}")
    logging.info(f"Unique PO numbers - Invoices: {sorted(df_invoices['po_number'].unique())}")
    logging.info(f"Unique PO numbers - Samples: {sorted(df_samples['po_number'].unique())}")

    # Filter out rows with null po_numbers
    df_pos = df_pos[df_pos["po_number"].notna() & (df_pos["po_number"] != "")]
    df_invoices = df_invoices[df_invoices["po_number"].notna() & (df_invoices["po_number"] != "")]
    df_samples = df_samples[df_samples["po_number"].notna() & (df_samples["po_number"] != "")]

    if df_pos.empty or df_invoices.empty or df_samples.empty:
        logging.error("All records filtered out due to missing po_numbers. Exiting.")
        return

    # Perform 3-Way Merge
    df_po_invoice = pd.merge(
        df_pos, df_invoices, on="po_number", how="outer", suffixes=("_po", "_invoice")
    )

    df_final_recon = pd.merge(
        df_po_invoice, df_samples, on="po_number", how="outer", suffixes=("", "_sample")
    )

    # Rename sample columns for clarity
    rename_map = {
        col: f"{col}_sample"
        for col in ["doc_type", "line_items", "source_file"]
        if col in df_final_recon.columns
    }
    if rename_map:
        df_final_recon = df_final_recon.rename(columns=rename_map)

    logging.info(f"Total reconciliation records (pre-check): {len(df_final_recon)}")

    # Apply Validation Logic with configurable checks
    df_final_recon["reconciliation_status"] = df_final_recon.apply(
        lambda row: check_reconciliation(
            row,
            check_amounts=args.check_amounts,
            check_quantities=args.check_quantities
        ),
        axis=1
    )

    # Create Audit Trail Outputs
    df_matched = df_final_recon[df_final_recon["reconciliation_status"] == "Matched"]
    df_exceptions = df_final_recon[df_final_recon["reconciliation_status"] != "Matched"]

    # Save results
    df_matched.to_csv("matched_reconciliation.csv", index=False)
    df_exceptions.to_csv("exceptions_reconciliation.csv", index=False)

    logging.info("--- Reconciliation Complete ---")
    logging.info(f"Successfully Matched: {len(df_matched)}")
    logging.info(f"Exceptions Found: {len(df_exceptions)}")
    logging.info(
        "Results saved to 'matched_reconciliation.csv' and 'exceptions_reconciliation.csv'"
    )


if __name__ == "__main__":
    main()
