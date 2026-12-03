#!/usr/bin/env bash
# The development overlay end to end on any machine with Docker (docs/session-kit.md, tools/host/rammp-dev): an image
# with this checkout's package installed stands in for the published one; a container started the way sheppy starts
# the feeding node (its own name kit-sheppy-feeding, /config and /runs mounted, no orchestrator, mock hardware); a
# stand-in `sheppy restart` that reruns that spec. Then: rammp-dev on (seeded from the image), a log line edited in
# <state>/dev, rammp-dev restart -> the edited line and DEVELOPMENT CODE in the node's log and `rammp check`; rammp-dev
# off -> both gone. Prints the edit-to-running turnaround. Removes only what it made (kit-* names).
#   bash tests/test_dev_overlay.sh
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=${BASE_IMAGE:-ghcr.io/rammp-org/rammp-feeding:latest}
IMG=kit-feeding:overlay-test
NAME=kit-sheppy-feeding
W=$(mktemp -d /tmp/kit_dev_XXXX)
STATE=$W/config
mkdir -p "$STATE" "$W/runs" "$W/bin" "$W/ctx"
SITE=/module_ws/install/rammp_feeding/lib/python3.10/site-packages/rammp_feeding
SHARE=/module_ws/install/rammp_feeding/share/rammp_feeding/config
cleanup() { docker rm -f $NAME >/dev/null 2>&1 || true; docker rmi $IMG >/dev/null 2>&1 || true; rm -rf "$W"; }
trap cleanup EXIT
fail() { echo "DEV OVERLAY FAILED: $*"; docker logs $NAME 2>&1 | tail -20; exit 1; }

# 1. the "published" image: this checkout's package and configs where colcon installs them
cp -r rammp_feeding config "$W/ctx/"
rm -rf "$W/ctx/rammp_feeding/__pycache__"
printf 'FROM %s\nCOPY rammp_feeding %s\nCOPY config %s\n' "$BASE" "$SITE" "$SHARE" > "$W/ctx/Dockerfile"
docker build -q -t $IMG "$W/ctx" >/dev/null

# 2. the node as sheppy runs it, and a stand-in `sheppy restart` that reruns the same spec
cat > "$W/bin/sheppy" <<EOF
#!/usr/bin/env bash
[ "\$1" = restart ] || exit 2
docker rm -f $NAME >/dev/null 2>&1 || true
docker run -d --name $NAME --user $(id -u):$(id -g) -e HOME=/tmp -v "$STATE:/config" -v "$W/runs:/runs" $IMG \
  ros2 launch rammp_feeding feeding.launch.py mock:=true use_orchestrator:=false >/dev/null
EOF
chmod +x "$W/bin/sheppy"
export PATH="$W/bin:$PATH" RAMMP_STATE="$STATE" RAMMP_CONTAINER_PREFIX=kit-sheppy- RAMMP_IMAGE=$IMG
DEV() { bash tools/host/rammp-dev "$@"; }
check() { docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$STATE:/config" -v "$W/runs:/runs" $IMG \
            python3 -m rammp_feeding.cli check 2>&1 || true; }
started() { docker logs --since "$(docker inspect -f '{{.State.StartedAt}}' $NAME)" $NAME 2>&1; }

sheppy restart feeding
for _ in $(seq 1 60); do started | grep -q "state /config" && break; sleep 0.5; done
started | grep -q "state /config" || fail "the node never started"
started | grep -q "DEVELOPMENT CODE" && fail "DEVELOPMENT CODE before rammp-dev on"
echo "  the node up on the stand-in published image"

# 3. on: the image's own code seeded into <state>/dev, an edit, a restart
DEV on | sed 's/^/  rammp-dev on: /'
F="$STATE/dev/rammp_feeding/config.py"
[ -f "$F" ] || fail "rammp-dev on seeded nothing"
MARK="KIT-DEV-EDIT-$$"
t0=$(python3 -c 'import time; print(time.time())')
sed -i.bak "s/line = \"state %s: cameras/line = \"$MARK state %s: cameras/" "$F" && rm -f "$F.bak"
grep -q "$MARK" "$F" || fail "the edit did not land"
DEV restart | sed 's/^/  rammp-dev restart: /'
for _ in $(seq 1 60); do started | grep -q "$MARK" && break; sleep 0.2; done
t1=$(python3 -c 'import time; print(time.time())')
started | grep -q "$MARK" || fail "the edited log line is not in the node's log"
started | grep -q "DEVELOPMENT CODE" || fail "no DEVELOPMENT CODE banner in the node's log"
started | grep "DEVELOPMENT CODE" | head -2 | sed 's/^/  log: /'
C=$(check)
echo "$C" | grep "DEVELOPMENT CODE" | head -1 | sed 's/^/  rammp check: /' || true
echo "$C" | grep -q "DEVELOPMENT CODE" || fail "rammp check does not say DEVELOPMENT CODE"
DEV status | sed 's/^/  rammp-dev status: /'
echo "  edit -> the node running it: $(python3 -c "print('%.1f' % ($t1 - $t0))") s"

# 4. off: the published image again
t2=$(python3 -c 'import time; print(time.time())')
DEV off | sed 's/^/  rammp-dev off: /'
started | grep -q "state /config" || fail "the node did not come back after off"
t3=$(python3 -c 'import time; print(time.time())')
started | grep -q "$MARK" && fail "the edited line still in the log after off"
started | grep -q "DEVELOPMENT CODE" && fail "DEVELOPMENT CODE after off"
check | grep -q "DEVELOPMENT CODE" && fail "rammp check still says DEVELOPMENT CODE after off"
ls "$STATE/dev.off" >/dev/null || fail "the overlay was not kept aside"
echo "  off -> the published image running: $(python3 -c "print('%.1f' % ($t3 - $t2))") s"
echo "DEV OVERLAY OK"
