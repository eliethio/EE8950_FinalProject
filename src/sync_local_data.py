import os
import io
import time
import random
import threading
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import scipy.io as sio
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaIoBaseDownload

SHARED_FOLDER_ID = "1R8d77tD55dV47bdycD_2ftmSM5w4Jl4M"
LOCAL_DATA_DIR = "/content/local_data"
MANIFEST_PATH = "results/manifest.csv"
SUBJECTS = ["Dog_1", "Patient_3", "Patient_4", "Patient_6"]


def get_drive_service():
    return build("drive", "v3", cache_discovery=False)


def list_children(service, parent_id, mime_filter=None):
    items = []
    page_token = None
    q = f"'{parent_id}' in parents and trashed = false"
    if mime_filter:
        q += f" and mimeType = '{mime_filter}'"
    while True:
        resp = (
            service.files()
            .list(
                q=q,
                fields="nextPageToken, files(id, name, mimeType)",
                pageSize=1000,
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
                pageToken=page_token,
            )
            .execute()
        )
        items.extend(resp.get("files", []))
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    return items


def is_valid_mat(path: str) -> bool:
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return False
    try:
        arr = sio.loadmat(path)["data"]
        return arr is not None and arr.size > 0
    except Exception:
        return False


def main():
    t0 = time.time()
    assert os.path.exists(MANIFEST_PATH), f"Missing {MANIFEST_PATH}"
    df = pd.read_csv(MANIFEST_PATH)
    active_mask = ~df["excluded"]
    active_df = df.loc[active_mask].copy()
    print(f"Loaded {MANIFEST_PATH}: {len(active_df)} active clips across {SUBJECTS}")

    print("Indexing shared Google Drive folder...")
    service = get_drive_service()

    top_folders = list_children(
        service, SHARED_FOLDER_ID, mime_filter="application/vnd.google-apps.folder"
    )
    folder_map = {f["name"]: f["id"] for f in top_folders}
    if not all(s in folder_map for s in SUBJECTS) and "Data" in folder_map:
        sub_folders = list_children(
            service, folder_map["Data"], mime_filter="application/vnd.google-apps.folder"
        )
        folder_map.update({f["name"]: f["id"] for f in sub_folders})

    missing_subjs = [s for s in SUBJECTS if s not in folder_map]
    assert not missing_subjs, f"Could not find subject folders {missing_subjs}. Found: {list(folder_map.keys())}"

    drive_file_index = {}
    for subj in SUBJECTS:
        files = list_children(service, folder_map[subj])
        for f in files:
            if f["name"].endswith(".mat"):
                drive_file_index[(subj, f["name"])] = f["id"]
        print(f"  Indexed {subj}: {sum(1 for k in drive_file_index if k[0] == subj)} .mat files in Drive")

    tasks = []
    already_ok = 0
    for idx, row in active_df.iterrows():
        subj = row["subject"]
        fname = os.path.basename(row["filepath"])
        dst_dir = os.path.join(LOCAL_DATA_DIR, subj)
        os.makedirs(dst_dir, exist_ok=True)
        dst_path = os.path.join(dst_dir, fname)
        file_id = drive_file_index.get((subj, fname))
        assert file_id is not None, f"Missing in Drive shared folder: {subj}/{fname}"
        if is_valid_mat(dst_path):
            already_ok += 1
            tasks.append((idx, subj, fname, file_id, dst_path, True))
        else:
            tasks.append((idx, subj, fname, file_id, dst_path, False))

    print(f"Pre-check complete: {already_ok}/{len(tasks)} already valid on local SSD; {len(tasks) - already_ok} remaining to download.")

    thread_local = threading.local()

    def get_thread_service():
        if not hasattr(thread_local, "svc"):
            thread_local.svc = build("drive", "v3", cache_discovery=False)
        return thread_local.svc

    def download_and_verify(task):
        idx, subj, fname, file_id, dst_path, skip = task
        if skip:
            return idx, dst_path, False

        svc = get_thread_service()
        for attempt in range(8):
            try:
                # Gentle pacing (~350-450 req/min across 6 workers) to stay well under Drive API per-minute quota
                time.sleep(0.08 + random.uniform(0.0, 0.05))
                req = svc.files().get_media(fileId=file_id, supportsAllDrives=True)
                buf = io.BytesIO()
                downloader = MediaIoBaseDownload(buf, req)
                done = False
                while not done:
                    _, done = downloader.next_chunk()
                with open(dst_path, "wb") as out_f:
                    out_f.write(buf.getvalue())
                if is_valid_mat(dst_path):
                    return idx, dst_path, True
            except HttpError as e:
                status = getattr(e.resp, "status", None)
                if status in (403, 429, 500, 502, 503, 504) and attempt < 7:
                    sleep_s = min(65.0, (12.0 * (1.6 ** attempt)) + random.uniform(1.0, 5.0))
                    time.sleep(sleep_s)
                    continue
                raise RuntimeError(f"HTTP {status} downloading {subj}/{fname}: {e}") from e
            except Exception as e:
                if attempt == 7:
                    raise RuntimeError(f"Failed downloading {subj}/{fname}: {e}") from e
                time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"Corrupt .mat after 8 attempts: {dst_path}")

    downloaded_count = 0
    verified_paths = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        for i, (idx, dst_path, did_download) in enumerate(ex.map(download_and_verify, tasks), 1):
            verified_paths[idx] = dst_path
            if did_download:
                downloaded_count += 1
            if i % 2500 == 0 or i == len(tasks):
                print(
                    f"  Progress: {i}/{len(tasks)} verified ({downloaded_count} newly downloaded, {time.time() - t0:.1f}s)"
                )

    for idx, dst_path in verified_paths.items():
        df.at[idx, "filepath"] = dst_path
    df.to_csv(MANIFEST_PATH, index=False)

    df_check = pd.read_csv(MANIFEST_PATH)
    active_check = df_check[~df_check["excluded"]]
    assert (active_check["filepath"].str.startswith(LOCAL_DATA_DIR)).all(), "Manifest still has non-local paths!"
    assert active_check["filepath"].apply(os.path.exists).all(), "Some manifest paths do not exist on disk!"

    print("\n=== CONFIRMATION SUMMARY ===")
    for subj in SUBJECTS:
        sub_c = active_check[active_check["subject"] == subj]
        print(
            f"  {subj:10s} | Active in manifest: {len(sub_c):4d} | "
            f"Valid on local SSD: {sub_c['filepath'].apply(os.path.exists).sum():4d} | "
            f"Sample path: {sub_c['filepath'].iloc[0]}"
        )
    print(f"All {len(active_check)} active .mat files verified in {LOCAL_DATA_DIR} and {MANIFEST_PATH} updated in {time.time() - t0:.1f}s!")