#!/usr/bin/env bash
# Builds the sample scenes in data/ (radar.csv, odometry.csv, ground_truth.json) from public sources.
#
#   tools/get_data.sh [all | sim | florence | truckscenes]      (default: all)
#
# Only the files that are needed are downloaded (HTTP range requests, bin/internal/fetch_zip_members.py),
# into data/raw/ (git-ignored). Resumable: files already downloaded are skipped.
#   sim          scenario1: synthetic, generated locally, nothing to download
#   florence     florence_c0: ~105 MB of the 1.2 GB Zenodo zip (one 5-min chunk). Needs 7z (p7zip-full)
#   truckscenes  ts_scene2: ~140 MB of the 9.6 GB MAN TruckScenes mini release (metadata + 2 front radars)
#
# Environment overrides: PY (python, default .venv/bin/python), DATA (output folder, default data),
# RAW (download folder, default $DATA/raw).
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-.venv/bin/python}"
DATA="${DATA:-data}"
RAW="${RAW:-$DATA/raw}"

FLORENCE_ZIP="https://zenodo.org/api/records/17907433/files/GTSI-HITACHI-ODT-dataset-main.zip/content"
FLORENCE_RELEASE="2024-07-01 ODT dataset"                      # the zip holds two releases of each chunk
FLORENCE_CHUNK="2021-08-04T17_07_46_2021-08-04-17-07-48_0"     # chunk 0 of the first session
TS_BASE="https://man-truckscenes.s3.amazonaws.com/release/mini"

get_sim() {
    echo "== Synthetic scenario -> $DATA/scenario1"
    "$PY" tools/scenario_simulation.py --out "$DATA/scenario1" --seed 1
}

get_florence() {
    echo "== Florence tram, GTSI-Hitachi ODT (doi:10.5281/zenodo.17907433, CC BY 4.0) -> $DATA/florence_c0"
    local sz chunk_csv
    sz="$(command -v 7z || command -v 7zz || command -v 7za || true)"
    if [ -z "$sz" ]; then
        echo "7z not found: install it (e.g. sudo apt install p7zip-full) and rerun"; exit 1
    fi
    # the chunk is a 5-volume 7z archive inside the Zenodo zip: fetch only those volumes
    "$PY" -I bin/internal/fetch_zip_members.py "$FLORENCE_ZIP" "$RAW/florence_archive" \
        "$FLORENCE_RELEASE/$FLORENCE_CHUNK.7z." --flat
    # extract only radar objects + IMU (the chunk also holds a 1.3 GB lidar file that is not used)
    "$sz" x "$RAW/florence_archive/$FLORENCE_CHUNK.7z.001" -o"$RAW/florence" -y -r \
        ThalesARS_CompleteObjectsFrame.csv ThalesIMU_GetDataFE_response.csv > /dev/null
    chunk_csv="$(find "$RAW/florence" -name ThalesARS_CompleteObjectsFrame.csv | head -n 1)"
    if [ -z "$chunk_csv" ]; then
        echo "ThalesARS_CompleteObjectsFrame.csv not found after extraction"; exit 1
    fi
    "$PY" tools/scenario_florence.py --chunks "$(dirname "$chunk_csv")" --out "$DATA/florence_c0" > /dev/null
    echo "   -> $DATA/florence_c0"
}

get_truckscenes() {
    echo "== MAN TruckScenes v1.2-mini, scene 2 (check the dataset licence on its website) -> $DATA/ts_scene2"
    "$PY" -I bin/internal/fetch_zip_members.py "$TS_BASE/man-truckscenes_metadata_v1.2-mini.zip" "$RAW" \
        "man-truckscenes/v1.2-mini/"
    "$PY" -I bin/internal/fetch_zip_members.py "$TS_BASE/man-truckscenes_sensordata_v1.2-mini.zip" "$RAW" \
        "/RADAR_LEFT_FRONT/" "/RADAR_RIGHT_FRONT/"
    "$PY" tools/scenario_truckscenes.py --root "$RAW/man-truckscenes" --scene 2 --out "$DATA/ts_scene2"
}

case "${1:-all}" in
    sim)         get_sim ;;
    florence)    get_florence ;;
    truckscenes) get_truckscenes ;;
    all)         get_sim; get_truckscenes; get_florence ;;
    *)           echo "usage: $0 [all | sim | florence | truckscenes]"; exit 2 ;;
esac
