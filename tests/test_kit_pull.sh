#!/bin/bash
# Test kit-pull against a local sshd container standing in for the robot.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
KP="$HERE/../tools/mac/kit-pull"
NAME=kit-pull-sshd; IMG=kit-pull-sshd:test; PORT=${KIT_PULL_TEST_PORT:-2222}
T=$(mktemp -d); CREATED_C=0; CREATED_I=0
cleanup() {
  [ "$CREATED_C" = 1 ] && docker rm -f "$NAME" >/dev/null 2>&1
  [ "$CREATED_I" = 1 ] && docker rmi "$IMG" >/dev/null 2>&1
  rm -rf "$T"
}
trap cleanup EXIT
fail() { echo "FAIL: $*" >&2; exit 1; }
ok() { echo "ok - $*"; }

docker image inspect "$IMG" >/dev/null 2>&1 && fail "image $IMG already exists; remove it first"
docker container inspect "$NAME" >/dev/null 2>&1 && fail "container $NAME already exists; remove it first"

# throwaway key + image build context
ssh-keygen -q -t ed25519 -N '' -f "$T/key" || fail keygen
mkdir "$T/ctx"; cp "$T/key.pub" "$T/ctx/authorized_keys"
cat > "$T/ctx/Dockerfile" <<'DF'
FROM alpine:3.20
RUN apk add --no-cache openssh rsync bash \
 && adduser -D -s /bin/bash alex && passwd -u alex \
 && mkdir -p /home/alex/.ssh /srv/rammp_feeding/runs /srv/rammp_feeding/config \
 && ssh-keygen -A \
 && printf 'PasswordAuthentication no\nKbdInteractiveAuthentication no\nPubkeyAuthentication yes\n' >> /etc/ssh/sshd_config
COPY authorized_keys /home/alex/.ssh/authorized_keys
RUN chown -R alex /home/alex/.ssh /srv/rammp_feeding && chmod 700 /home/alex/.ssh && chmod 600 /home/alex/.ssh/authorized_keys
CMD ["/usr/sbin/sshd","-D","-e"]
DF
CREATED_I=1
docker build -q -t "$IMG" "$T/ctx" >/dev/null || fail "image build"
CREATED_C=1
docker run -d --name "$NAME" -p 127.0.0.1:$PORT:22 "$IMG" >/dev/null || fail "container start"

# fake robot data, built as alex
TODAY=$(date +%Y%m%d); YEST=$(date -v-1d +%Y%m%d)
RUNS="${YEST}_093000_pick-fork ${YEST}_150000_put-back ${TODAY}_080000_feed ${TODAY}_101500_pick-fork ${TODAY}_171500_pick-fork"
{
  echo 'cd /srv/rammp_feeding/runs'
  for r in $RUNS; do
    echo "mkdir -p $r/images $r/depth"
    echo "echo '{}' > $r/session.json; echo a: 1 > $r/config.yaml; echo log > $r/log.txt; echo '{}' > $r/events.jsonl"
    echo "head -c 2000 /dev/urandom > $r/data.npz; head -c 3000 /dev/urandom > $r/images/f0.jpg; head -c 50000 /dev/urandom > $r/depth/d0.npy"
  done
  echo "ln -s ${TODAY}_171500_pick-fork latest; mkdir junk_dir; echo x > notes.txt"
  echo "cd ../config; echo site: x > local.yaml; echo kit: y > kit.yaml; mkdir kit; echo z > kit/a.yaml; echo secret > other.yaml"
} > "$T/seed.sh"
docker cp "$T/seed.sh" "$NAME:/tmp/seed.sh" && docker exec -u alex "$NAME" bash /tmp/seed.sh || fail seed

SSHO="-i $T/key -o IdentitiesOnly=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR"
for i in $(seq 30); do ssh -p $PORT $SSHO alex@127.0.0.1 true 2>/dev/null && break; sleep 0.5; done
ssh -p $PORT $SSHO alex@127.0.0.1 true || fail "stand-in sshd not reachable"
# password login must be refused
ssh -p $PORT -o PubkeyAuthentication=no -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR alex@127.0.0.1 true 2>/dev/null && fail "password auth accepted"
ok "stand-in up, key auth only"

export RAMMP_KIT_CONF="$T/kit.conf"
cat > "$RAMMP_KIT_CONF" <<CONF
ROBOT=alex@127.0.0.1
ROBOT_PORT=$PORT
SSH_OPTS="$SSHO"
EVIDENCE=$T/evidence
CONF
SESS="$T/evidence/$(date +%Y-%m-%d)-robot-session"
reset() { rm -rf "$T/evidence"; }
runs_pulled() { ls "$SESS/runs" 2>/dev/null | tr '\n' ' '; }
remote_count() { docker exec "$NAME" sh -c 'find /srv/rammp_feeding | wc -l'; }
BEFORE=$(remote_count)

reset; s=$(perl -MTime::HiRes=time -e "printf '%d', time*1000"); OUT=$("$KP" 2>&1) || fail "default pull: $OUT"; e=$(perl -MTime::HiRes=time -e "printf '%d', time*1000")
DEFAULT_MS=$((e-s))
[ "$(runs_pulled)" = "${TODAY}_171500_pick-fork " ] || fail "default pulled: $(runs_pulled)"
[ "$(echo "$OUT" | tail -n1)" = "$SESS" ] || fail "last line not dest path: $OUT"
echo "$OUT" | grep -q "^${TODAY}_171500_pick-fork  " || fail "no per-folder line: $OUT"
ok "default pulls exactly the latest"
[ -f "$SESS/runs/${TODAY}_171500_pick-fork/depth/d0.npy" ] || fail "npy missing in default"
ls "$SESS"/config-*/local.yaml "$SESS"/config-*/kit.yaml "$SESS"/config-*/kit/a.yaml >/dev/null || fail "config snapshot"
[ ! -e "$SESS"/config-*/other.yaml ] || fail "config snapshot copied unrelated file"
ok "config snapshot exists"

reset; "$KP" 2 >/dev/null || fail "N=2"
[ "$(runs_pulled)" = "${TODAY}_101500_pick-fork ${TODAY}_171500_pick-fork " ] || fail "2 pulled: $(runs_pulled)"
ok "2 pulls two"

reset; "$KP" --today >/dev/null || fail today
[ "$(runs_pulled)" = "${TODAY}_080000_feed ${TODAY}_101500_pick-fork ${TODAY}_171500_pick-fork " ] || fail "today pulled: $(runs_pulled)"
ok "--today pulls only today's"

reset; "$KP" --since 1000 >/dev/null || fail since
[ "$(runs_pulled)" = "${TODAY}_101500_pick-fork ${TODAY}_171500_pick-fork " ] || fail "since 1000: $(runs_pulled)"
reset; "$KP" --since 10:16 >/dev/null || fail since2
[ "$(runs_pulled)" = "${TODAY}_171500_pick-fork " ] || fail "since 10:16: $(runs_pulled)"
reset; "$KP" --since 2359 >/dev/null 2>&1 && fail "since with no match should fail"
ok "--since filters by time"

reset; "$KP" "${YEST}_150000_put-back" "${TODAY}_080000_feed" >/dev/null || fail named
[ "$(runs_pulled)" = "${YEST}_150000_put-back ${TODAY}_080000_feed " ] || [ "$(runs_pulled)" = "${TODAY}_080000_feed ${YEST}_150000_put-back " ] || fail "named pulled: $(runs_pulled)"
ok "named folders work"

reset; "$KP" --no-depth 2 >/dev/null || fail nodepth
[ -z "$(find "$SESS/runs" -name '*.npy')" ] || fail "npy present with --no-depth"
[ -f "$SESS/runs/${TODAY}_171500_pick-fork/images/f0.jpg" ] || fail "jpg missing with --no-depth"
ok "--no-depth leaves out .npy"

# re-pull updates, does not delete local extras
touch "$SESS/runs/${TODAY}_171500_pick-fork/local_note"
"$KP" >/dev/null || fail repull
[ -e "$SESS/runs/${TODAY}_171500_pick-fork/local_note" ] || fail "re-pull deleted local file"
ok "re-pull is non-destructive"

reset; "$KP" --dest "$T/other" >/dev/null || fail dest
[ -d "$T/other/$(date +%Y-%m-%d)-robot-session/runs/${TODAY}_171500_pick-fork" ] || fail "--dest ignored"
ok "--dest works"

reset; "$KP" nope_not_a_run >/dev/null 2>&1 && fail "bad name should exit non-zero"
ok "bad name exits non-zero"

RAMMP_KIT_CONF="$T/missing.conf" "$KP" >/dev/null 2>&1; [ $? = 2 ] || fail "missing config should exit 2"
echo 'ROBOT=' > "$T/empty.conf"; RAMMP_KIT_CONF="$T/empty.conf" "$KP" >/dev/null 2>&1; [ $? = 2 ] || fail "empty ROBOT should exit 2"
ok "missing config / ROBOT exit 2"

[ "$(remote_count)" = "$BEFORE" ] || fail "stand-in file count changed"
docker exec "$NAME" test -f /srv/rammp_feeding/runs/${YEST}_093000_pick-fork/depth/d0.npy || fail "remote file gone"
ok "nothing removed on the stand-in"

# kit-push: this checkout into <config>/dev on the stand-in, DEV_INFO written, rammp-dev asked to turn it on
# (rammp-dev itself, needing Docker and sheppy: tests/test_dev_overlay.sh)
OUT=$(REMOTE_DEV_CMD="echo rammp-dev" "$HERE/../tools/mac/kit-push" 2>&1) || fail "kit-push: $OUT"
docker exec "$NAME" test -f /srv/rammp_feeding/config/dev/rammp_feeding/config.py || fail "kit-push: no package"
docker exec "$NAME" test -f /srv/rammp_feeding/config/dev/config/rammp.yaml || fail "kit-push: no configs"
docker exec "$NAME" grep -q '"commit"' /srv/rammp_feeding/config/dev/DEV_INFO.json || fail "kit-push: no DEV_INFO"
echo "$OUT" | grep -q "rammp-dev on" || fail "kit-push did not call rammp-dev on: $OUT"
OUT=$(REMOTE_DEV_CMD="echo rammp-dev" "$HERE/../tools/mac/kit-push" --off 2>&1) || fail "kit-push --off"
echo "$OUT" | grep -q "rammp-dev off" || fail "kit-push --off did not call rammp-dev off: $OUT"
ok "kit-push copies the checkout and calls rammp-dev on / off"

echo "default pull took ${DEFAULT_MS} ms"
echo "KIT PULL OK"
