# Claude session links are private to the account that ran them.
# Machine-specific strings (other drives, the machine name, the user name) live only in each clone's
# git config, so the public tree never lists them: git config --add basalt.privatePattern '<ERE>'
private_patterns() {
    cat <<'PATTERNS'
[A-Za-z]:[\/]+Users[\/]+[^\/[:space:]]+
/home/[A-Za-z0-9._-]+/
/Users/[A-Za-z0-9._-]+/
(^|[^A-Za-z0-9])[ABD-Z]:[\/]+[A-Za-z]
claude\.ai/(code|project|chat|share)
PATTERNS
    git config --get-all basalt.privatePattern
}

# Filters stdin to the lines that match; exit status 0 when any did.
match_private() {
    pattern_file=$(mktemp) || exit 2
    private_patterns > "$pattern_file"
    grep -E -f "$pattern_file"
    status=$?
    rm -f "$pattern_file"
    return $status
}
