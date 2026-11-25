#!/bin/sh
set -eu

download_file() {
    target=$1
    url=$2

    if [ -f "$target" ] && gzip -t "$target" >/dev/null 2>&1; then
        return
    fi

    tmp="${target}.part.$$"
    if ! curl --fail --location --retry 3 --connect-timeout 20 --output "$tmp" "$url"; then
        rm -f "$tmp"
        printf 'Download failed: %s\n' "$url" >&2
        return 1
    fi
    if ! gzip -t "$tmp" >/dev/null 2>&1; then
        rm -f "$tmp"
        printf 'Downloaded file is not a valid gzip archive: %s\n' "$url" >&2
        return 1
    fi
    mv "$tmp" "$target"
}

ensure_dataset() {
    dataset=$1
    case "$dataset" in
        mnist)
            data_dir=${MNIST_DIR:-/data/mnist}
            base_url=https://ossci-datasets.s3.amazonaws.com/mnist
            ;;
        fmnist)
            data_dir=${FMNIST_DIR:-/data/fmnist}
            base_url=https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion
            ;;
        *)
            printf 'Unsupported dataset: %s\n' "$dataset" >&2
            return 2
            ;;
    esac

    mkdir -p "$data_dir"
    for file in \
        train-images-idx3-ubyte.gz \
        train-labels-idx1-ubyte.gz \
        t10k-images-idx3-ubyte.gz \
        t10k-labels-idx1-ubyte.gz
    do
        download_file "$data_dir/$file" "$base_url/$file"
    done
}

case "${1:-}" in
    task_seg.py|*/task_seg.py)
        ensure_dataset mnist
        ;;
    task_cls.py|*/task_cls.py)
        if [ "$#" -lt 2 ]; then
            printf 'Usage: task_cls.py {mnist|fmnist} ...\n' >&2
            exit 2
        fi
        ensure_dataset "$2"
        ;;
esac

exec python "$@"
