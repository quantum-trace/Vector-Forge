"""Verified asset downloads for VectorForge cloud deployment."""

import hashlib
import os
from pathlib import Path

import requests


RELEASE_BASE = (
    "https://github.com/quantum-trace/"
    "Vector-Forge/releases/download/"
    "cloud-assets-v1"
)


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def download_verified(filename, destination, expected_sha256):
    if Path(filename).name != filename:
        raise ValueError("Invalid asset filename")

    destination = Path(destination)
    destination.parent.mkdir(
        parents=True, exist_ok=True
    )

    if destination.exists():
        if sha256_file(destination) == expected_sha256:
            print(f"Asset already verified: {filename}")
            return destination

    temporary = destination.with_suffix(
        destination.suffix + ".partial"
    )

    digest = hashlib.sha256()

    try:
        with requests.get(
            f"{RELEASE_BASE}/{filename}",
            stream=True,
            timeout=(30, 120)
        ) as response:

            response.raise_for_status()

            with temporary.open("wb") as handle:
                for chunk in response.iter_content(
                    chunk_size=1024 * 1024
                ):
                    if chunk:
                        handle.write(chunk)
                        digest.update(chunk)

        if digest.hexdigest() != expected_sha256:
            raise RuntimeError(
                f"Checksum mismatch: {filename}"
            )

        os.replace(temporary, destination)

        print(f"Downloaded and verified: {filename}")

        return destination

    finally:
        temporary.unlink(missing_ok=True)


def extract_verified_archive(archive, destination):
    """Extract a previously verified archive into staging."""
    import tarfile

    destination = Path(destination)

    # Require a fresh staging directory.
    destination.mkdir(parents=True, exist_ok=False)

    try:
        with tarfile.open(archive, mode="r:*") as tar:
            for member in tar:
                if not (member.isfile() or member.isdir()):
                    raise ValueError(
                        f"Unsupported archive entry: {member.name}"
                    )

                tar.extract(
                    member,
                    path=destination,
                    filter="data"
                )

        print(f"Archive extracted: {archive}")

    except Exception:
        import shutil
        shutil.rmtree(destination)
        raise

    return destination


def assemble_archive(parts, destination):
    """Combine verified archive parts in their supplied order."""
    import shutil

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    parts = [Path(part) for part in parts]

    if not parts:
        raise ValueError("No archive parts supplied")

    for part in parts:
        if not part.is_file():
            raise FileNotFoundError(part)

    temporary = destination.with_suffix(
        destination.suffix + ".partial"
    )

    try:
        with temporary.open("wb") as output:
            for part in parts:
                with part.open("rb") as source:
                    shutil.copyfileobj(
                        source, output,
                        length=1024 * 1024
                    )

        os.replace(temporary, destination)

        print(f"Archive assembled: {destination}")

    finally:
        temporary.unlink(missing_ok=True)

    return destination


from contextlib import contextmanager
import fcntl


@contextmanager
def initialization_lock(project):
    """Allow only one asset initializer at a time."""
    project = Path(project)

    lock_path = project / ".cloud_assets.lock"

    with lock_path.open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)

        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def validate_collection(root, manifest):
    """Validate extracted collection before activation."""
    import json

    root = Path(root)

    mapping = json.loads(
        (root / "image_ids.json").read_text()
    )

    expected = manifest["indexed_images"]

    if len(mapping) != expected:
        raise RuntimeError("Unexpected image count")

    if len(set(mapping.values())) != expected:
        raise RuntimeError("Duplicate vector IDs")

    for key in mapping:
        if key.startswith(("coco/", "visual_genome/")):
            dataset, filename = key.split("/", 1)
            path = root / "datasets" / dataset / "images" / filename
        else:
            path = root / "images" / key

        if not path.resolve().is_relative_to(root.resolve()):
            raise RuntimeError("Unsafe image path")

        if not path.is_file():
            raise RuntimeError(f"Missing image: {key}")

    required = [
        "data/images/snapshot.vf",
        "data/semantic_relationships.json",
        "data/visual_query_vocabulary.json",
        "data/visual_query_phrases.json",
        "datasets/visual_genome/pilot/annotations/scene_graphs_1000.jsonl"
    ]

    for name in required:
        if not (root / name).is_file():
            raise RuntimeError(f"Missing resource: {name}")

    print(f"Collection validated: {expected} images")


def prepare_cloud_assets(
    project, local_assets=None, activate_to=None
):
    """Prepare a verified collection in an isolated directory."""
    import json
    import shutil
    import tempfile

    project = Path(project).resolve()

    manifest = json.loads(
        (project / "cloud_asset_manifest.json").read_text()
    )

    with initialization_lock(project):
        with tempfile.TemporaryDirectory(
            prefix="vf-assets-",
            dir=project
        ) as tmp:

            work = Path(tmp)

            def obtain(entry):
                name = entry["filename"]

                if Path(name).name != name:
                    raise ValueError("Invalid asset name")

                if local_assets is not None:
                    path = Path(local_assets) / name

                    if sha256_file(path) != entry["sha256"]:
                        raise RuntimeError(
                            f"Checksum mismatch: {name}"
                        )
                else:
                    path = download_verified(
                        name,
                        work / name,
                        entry["sha256"]
                    )

                if path.stat().st_size != entry["size_bytes"]:
                    raise RuntimeError(
                        f"Size mismatch: {name}"
                    )

                return path

            collection = obtain(manifest["collection"])

            staged = extract_verified_archive(
                collection, work / "collection"
            )

            validate_collection(staged, manifest)

            parts = [
                obtain(entry)
                for entry in manifest["blip_parts"]
            ]

            combined = assemble_archive(
                parts, work / "blip-cache.tar"
            )

            features = extract_verified_archive(
                combined, work / "features"
            )

            cache = features / "data" / "blip_visual_features"

            count = sum(1 for _ in cache.rglob("*.npy"))

            if count != manifest["blip_features"]:
                raise RuntimeError(
                    f"Unexpected BLIP feature count: {count}"
                )

            print(f"BLIP cache validated: {count} features")

            shutil.move(
                str(cache),
                str(staged / "data" / "blip_visual_features")
            )

            print("All deployment resources validated")

            if activate_to is not None:
                target = Path(activate_to).resolve()

                if target.exists():
                    raise FileExistsError(
                        f"Activation target already exists: {target}"
                    )

                target.parent.mkdir(
                    parents=True, exist_ok=True
                )

                os.rename(staged, target)

                print(f"Resources activated: {target}")

            return {
                "indexed_images": manifest["indexed_images"],
                "blip_features": count,
                "validated": True
            }


def connect_resource_paths(project, activated):
    """Connect activated assets without replacing existing files."""

    project = Path(project).resolve()
    activated = Path(activated).resolve()

    names = [
        "images",
        "datasets",
        "data",
        "image_ids.json"
    ]

    pending = []

    # Validate every destination before creating links.
    for name in names:
        source = activated / name
        target = project / name

        if not source.exists():
            raise FileNotFoundError(source)

        if target.is_symlink():
            if target.resolve() != source.resolve():
                raise RuntimeError(
                    f"Unexpected resource link: {target}"
                )
            continue

        if target.exists():
            raise FileExistsError(
                f"Existing resource protected: {target}"
            )

        pending.append((source, target))

    created = []

    try:
        for source, target in pending:
            target.symlink_to(
                source,
                target_is_directory=source.is_dir()
            )

            created.append(target)

            print(f"Resource connected: {target.name}")

    except Exception:
        for target in reversed(created):
            target.unlink(missing_ok=True)
        raise

    return True


def initialize_cloud_resources(project, local_assets=None):
    """Initialize cloud resources once per filesystem."""

    project = Path(project).resolve()
    activated = project / ".cloud_resources_v1"

    lock_path = project / ".cloud_startup.lock"

    with lock_path.open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)

        try:
            names = [
                "images",
                "datasets",
                "data",
                "image_ids.json"
            ]

            for name in names:
                target = project / name

                if target.is_symlink():
                    if target.resolve() != (
                        activated / name
                    ).resolve():
                        raise RuntimeError(
                            f"Unexpected link: {target}"
                        )

                elif target.exists():
                    raise FileExistsError(
                        f"Existing resource protected: {target}"
                    )

            if not activated.exists():
                prepare_cloud_assets(
                    project,
                    local_assets=local_assets,
                    activate_to=activated
                )

            connect_resource_paths(project, activated)

            print("VectorForge cloud resources ready")

            return True

        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
