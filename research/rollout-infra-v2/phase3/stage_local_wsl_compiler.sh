#!/usr/bin/env bash
# Extract a local Ubuntu C/C++ toolchain without installing system packages.
set -euo pipefail
grep -qi microsoft /proc/sys/kernel/osrelease
root=${LOCAL_WSL_ROOT:-"$HOME/phase3-local-vllm-0110-cu128"}
compiler="$root/toolchain"
cache="$root/cache/debs"
mkdir -p "$root/logs" "$cache" "$compiler" "$root/bin"
if [[ $(findmnt -n -o FSTYPE -T "$compiler") != ext4 ]]; then
    echo 'Stage the toolchain on native WSL2 ext4' >&2
    exit 2
fi
exec > >(tee "$root/logs/native-toolchain.log") 2>&1
mapfile -t packages < <(apt-get -s --no-install-recommends install gcc g++ libc6-dev | awk '/^Inst / {print $2}')
if (( ${#packages[@]} == 0 )); then
    echo 'APT reports that the system compiler is already installed'
    gcc --version | sed -n '1p'
    g++ --version | sed -n '1p'
    exit 0
fi
cd "$cache"
apt-get --print-uris download "${packages[@]}" > apt-packages.txt
while read -r uri file _ identity; do
    uri=${uri#\'}
    uri=${uri%\'}
    case "$identity" in
        SHA512:*) checker=sha512sum ;;
        SHA256:*) checker=sha256sum ;;
        *) echo "No strong APT checksum for $file" >&2; exit 1 ;;
    esac
    if [[ ! -f "$file" ]]; then
        if ! curl --fail --silent --show-error --location --max-time 180 "${uri/#http:/https:}" -o "$file.part"; then
            # Superseded Ubuntu packages may remain in the primary Launchpad archive.
            curl --fail --silent --show-error --location --max-time 180 \
                "https://launchpad.net/ubuntu/+archive/primary/+files/${uri##*/}" -o "$file.part"
        fi
        mv "$file.part" "$file"
    fi
    printf '%s  %s\n' "${identity#*:}" "$file" | "$checker" -c
    dpkg-deb -x "$file" "$compiler"
done < apt-packages.txt

for cmd in gcc g++; do
    cat > "$root/bin/$cmd" <<'STUB'
#!/usr/bin/env bash
set -euo pipefail
compiler=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../toolchain" && pwd)
name=${0##*/}
multi="$compiler/usr/lib/x86_64-linux-gnu"
export LD_LIBRARY_PATH="$multi${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
inc="$compiler/usr/include"
exec "$compiler/usr/bin/$name" --sysroot="$compiler" -B"$multi/" -isystem "$inc" -isystem "$inc/x86_64-linux-gnu" "$@"
STUB
    chmod +x "$root/bin/$cmd"
done
for link in libc.so.6 libm.so.6 libmvec.so.1 libstdc++.so.6 libgcc_s.so.1; do
    if [[ ! -e "$compiler/usr/lib/x86_64-linux-gnu/$link" ]]; then
        ln -s "/usr/lib/x86_64-linux-gnu/$link" "$compiler/usr/lib/x86_64-linux-gnu/$link"
    fi
done
mkdir -p "$compiler/lib64"
if [[ ! -e "$compiler/lib64/ld-linux-x86-64.so.2" ]]; then
    ln -s /lib64/ld-linux-x86-64.so.2 "$compiler/lib64/ld-linux-x86-64.so.2"
fi
printf '#include <stdio.h>\nint f(void) {return puts("ok");}\n' > "$compiler/check.c"
printf '#include <vector>\nint f() {return std::vector<int>(1).size();}\n' > "$compiler/check.cpp"
"$root/bin/gcc" -shared -fPIC "$compiler/check.c" -o "$compiler/check-c.so"
"$root/bin/g++" -shared -fPIC "$compiler/check.cpp" -o "$compiler/check-cxx.so"
"$root/bin/gcc" --version | sed -n '1p'
"$root/bin/g++" --version | sed -n '1p'
ldd "$compiler/check-cxx.so"
