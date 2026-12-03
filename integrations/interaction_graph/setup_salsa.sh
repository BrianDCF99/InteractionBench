#!/bin/sh
set -eu

repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
integration="$repo/integrations/interaction_graph"
destination="$repo/runs/interaction-graph"

if [ -e "$destination" ]; then
    printf 'The Salsa setup directory already exists at %s\n' "$destination" >&2
    exit 1
fi

docker info --format '{{.ServerVersion}}' >/dev/null
mkdir -p "$repo/runs"
staging=$(mktemp -d "$repo/runs/.salsa.XXXXXX")
trap 'rm -rf -- "$staging"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

setup_dir="$staging/setup"
build="$staging/docker"
generated="$staging/generated"
mkdir -p "$setup_dir" "$generated/policies" "$build"

git clone --no-checkout --filter=blob:none \
    https://github.com/DragonMyth/InteractionGraphS23.git "$setup_dir/upstream"
git -C "$setup_dir/upstream" checkout --detach 2907ea577faf5de847dffe236dae265dab046ccc
git clone --no-checkout --filter=blob:none \
    https://github.com/DragonMyth/fairmotion.git "$build/fairmotion"
git -C "$build/fairmotion" checkout --detach c1032fc18d046e866bf2a6827aba862b1054d933

cp "$integration/Dockerfile" "$build/Dockerfile"
printf 'fairmotion/.git\n' > "$build/.dockerignore"
docker build --platform linux/amd64 -t interactiongraph-local:setup "$build"
docker build --platform linux/amd64 -t interactiongraph-local:export - <<'DOCKERFILE'
FROM interactiongraph-local:setup
RUN python -m pip install onnx==1.13.1
DOCKERFILE

exporter="$integration/src/interactionbench_salsa/export_policies.py"
worker="$integration/src/interactionbench_salsa/bullet_scene.py"
docker run --rm --platform linux/amd64 --network none --shm-size 1g --cpus 4 \
    -e PYOPENGL_PLATFORM=osmesa -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
    -e PYTHONPATH=/upstream \
    -v "$setup_dir/upstream:/upstream:ro" \
    -v "$generated:/out" \
    -v "$exporter:/export_policies.py:ro" -v "$worker:/bullet_scene.py:ro" -w /tmp \
    interactiongraph-local:export sh -ec '
        python -u /export_policies.py /out/policies
        python -u /bullet_scene.py --visuals /out/visuals.json
    '

cp "$integration/salsa.json" "$setup_dir/salsa.json"
# A directory created by another setup script must not receive a nested setup.
mkdir "$destination"
mv "$setup_dir/upstream" "$generated/policies" "$generated/visuals.json" \
    "$setup_dir/salsa.json" "$destination/"
printf '%s\n' "$destination/salsa.json"
