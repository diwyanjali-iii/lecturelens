#!/bin/sh
set -eu

project_dir=$(CDPATH='' cd -- "$(/usr/bin/dirname -- "$0")" && /bin/pwd -P)
url=http://127.0.0.1:8765

fail() {
    printf 'LectureLens: %s\n' "$1" >&2
    if [ -t 1 ]; then
        /usr/bin/osascript - "$1" >/dev/null 2>&1 <<'APPLESCRIPT' || :
on run argv
    display alert "LectureLens could not open" message (item 1 of argv) as critical
end run
APPLESCRIPT
    fi
    exit 1
}

is_ready() {
    /usr/bin/curl -fsS --noproxy '*' --max-time 1 "$url/login" 2>/dev/null |
        /usr/bin/grep -Fq '<title>Sign in · LectureLens</title>'
}

open_site() {
    /usr/bin/open "$url/" || fail "The server is running. Open $url/ in your browser."
}

if is_ready; then
    open_site
    exit 0
fi

python="$project_dir/.venv/bin/python"
[ -x "$python" ] || fail "Run ./scripts/setup from the LectureLens project folder, then open this launcher again."

# Give each checkout a stable launchd job so repeated clicks share one server.
checkout=$(/usr/bin/printf '%s' "$project_dir" | /usr/bin/shasum -a 256 | /usr/bin/cut -c 1-24)
label="local.lecturelens.$checkout"
job="gui/$(/usr/bin/id -u)/$label"
log_dir="$HOME/Library/Logs/LectureLens"
server_log="$log_dir/$checkout.log"
umask 077
/bin/mkdir -p "$log_dir" || fail "Could not create the log folder at $log_dir."
/usr/bin/touch "$server_log" || fail "Could not open the log at $server_log."

if /bin/launchctl print "$job" >/dev/null 2>&1; then
    /bin/launchctl kickstart "$job" 2>>"$server_log" ||
        fail "macOS could not start LectureLens. See $server_log."
else
    if /usr/bin/nc -z -G 1 127.0.0.1 8765 >/dev/null 2>&1 &&
        ! /bin/launchctl print "$job" >/dev/null 2>&1; then
        # A manual start may have finished since the first readiness check.
        if is_ready; then
            open_site
            exit 0
        fi
        fail "Another service is using port 8765. Close it and try again."
    fi
    # launchd owns the server process, so closing Terminal or an editor leaves it running.
    /bin/launchctl submit -l "$label" -o "$server_log" -e "$server_log" -- \
        /bin/sh -c 'cd "$1" && exec "$2" -m uvicorn lecturelens.web:create_app --factory --host 127.0.0.1 --port 8765 --no-access-log' \
        lecturelens "$project_dir" "$python" 2>>"$server_log" ||
        /bin/launchctl print "$job" >/dev/null 2>&1 ||
        fail "macOS could not start LectureLens. See $server_log."
fi

deadline=$(( $(/bin/date +%s) + 20 ))
until is_ready; do
    [ "$(/bin/date +%s)" -lt "$deadline" ] ||
        fail "LectureLens did not respond within 20 seconds. See $server_log."
    /bin/sleep 0.25
done
open_site
