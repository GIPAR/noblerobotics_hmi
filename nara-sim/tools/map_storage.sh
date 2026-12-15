#!/usr/bin/env bash
# Source after setting NARA_REPO_ROOT or NARA_HMI_ROOT. Keep SLAM and semantic
# memory on the same persisted session when a running/stopped Nav2 is reused.
nara_resolve_map_storage() {
    local repo_root="$1" mounted_maps
    mounted_maps="$(docker inspect nara_navigation_stack --format '{{range .Mounts}}{{if eq .Destination "/workspace/nara-sim/evidence/maps"}}{{.Source}}{{end}}{{end}}' 2>/dev/null || true)"
    if [[ -n "$mounted_maps" && -n "${NARA_MAPS_HOST:-}" && "$(realpath -m "$NARA_MAPS_HOST")" != "$(realpath -m "$mounted_maps")" ]]; then
        echo 'NARA_MAPS_HOST difere do mapa montado no Nav2 existente. Não misture sessões de SLAM e memória semântica.' >&2
        return 1
    fi
    export NARA_MAPS_HOST="${NARA_MAPS_HOST:-${mounted_maps:-$repo_root/nara-sim/evidence/maps}}"
}
