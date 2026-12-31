# Check every `kani::cover!` in a Kani run is reached.
#
# A proof passes whatever its assumptions rule out, so each proof's covers
# say the cases it is about are reached. Every cover must be SATISFIED,
# except the ones listed as dead: covers a proof's size rules out (a cover
# under `if N >= 2` in a proof of one candidate). A dead cover must be
# UNREACHABLE, so a listed cover that becomes reachable fails too and the
# list stays exact. The run must report exactly `want` covers, so a cover
# deleted from a proof fails too.
#
# Usage: awk -v want=N -f kani_covers.awk DEAD_LIST KANI_LOG
#   DEAD_LIST: one `harness: description` per line, blank lines ignored.
#   KANI_LOG: Kani's regular (not terse) output.

FNR == NR {
    if ($0 ~ /^[[:space:]]*$/) next
    split_at = index($0, ": ")
    if (split_at == 0) { print "malformed dead cover: " $0; bad = 1; next }
    harness = substr($0, 1, split_at - 1)
    sub(/^[[:space:]]+/, "", harness)
    dead[harness SUBSEP substr($0, split_at + 2)] = 1
    next
}

/^Checking harness / {
    harness = $3
    sub(/\.\.\.$/, "", harness)
    sub(/.*::/, "", harness)
    next
}

/^Check [0-9]+: / { is_cover = ($3 ~ /\.cover\./); status = ""; next }

is_cover && /- Status: / { status = $NF; next }

is_cover && /- Description: / {
    description = $0
    sub(/^[^"]*"/, "", description)
    sub(/"[^"]*$/, "", description)
    key = harness SUBSEP description
    covers++
    if (key in dead) {
        if (status == "UNREACHABLE") { used[key] = 1 }
        else { print "listed as dead but " status ": " harness ": " description; bad = 1 }
    } else if (status != "SATISFIED") {
        print "unmet cover, " status ": " harness ": " description; bad = 1
    }
    is_cover = 0
}

END {
    for (key in dead) {
        if (!(key in used)) {
            split(key, part, SUBSEP)
            print "dead cover not seen: " part[1] ": " part[2]; bad = 1
        }
    }
    print covers + 0 " covers checked, " want + 0 " expected"
    exit bad || covers + 0 != want + 0
}
