#!/usr/bin/env bash
# For .github/workflows/lamplight-newer.yml: what's new in the other engines we take ideas from (lamplight/ci/watch.json),
# since we last studied each one. Writes Markdown to OUT (default watch.md) and prints "result=new" or "result=none".
# Read-only: public GitHub API calls through gh (GH_TOKEN). A repo that can't be read is listed, never fatal.
# Usage: bash lamplight/ci/watch-engines.sh [watch.json] [OUT]
set -uo pipefail
cfg=${1:-lamplight/ci/watch.json}; out=${2:-watch.md}
n=$(jq '.repos | length' "$cfg"); found=0
{
  echo "### What's new in the engines we learn from"
  echo
  for i in $(seq 0 $((n - 1))); do
    repo=$(jq -r ".repos[$i].repo" "$cfg"); br=$(jq -r ".repos[$i].branch // empty" "$cfg")
    why=$(jq -r ".repos[$i].why" "$cfg"); mode=$(jq -r ".repos[$i].watch" "$cfg"); since=$(jq -r ".repos[$i].studied" "$cfg")
    if [ "$mode" = releases ]; then
      rows=$(gh api "repos/$repo/releases?per_page=20" --jq "[.[] | select(.draft | not) | select(.published_at >= \"${since}T00:00:00Z\")] | .[] | \"  - [\(.tag_name)](\(.html_url)) \(.published_at[0:10])\"" 2>/dev/null) || { echo "- **$repo**: couldn't read it this week"; continue; }
    else
      q="since=${since}T00:00:00Z&per_page=100"; [ -n "$br" ] && q="$q&sha=$br"
      rows=$(gh api "repos/$repo/commits?$q" --jq '.[] | "  - [`\(.sha[0:8])`](\(.html_url)) \(.commit.author.date[0:10]) \(.commit.message | split("\n")[0] | .[0:100])"' 2>/dev/null) || { echo "- **$repo**: couldn't read it this week"; continue; }
    fi
    c=$(printf '%s' "$rows" | grep -c . || true)
    if [ "$c" -gt 0 ]; then
      found=1
      echo "- **[$repo](https://github.com/$repo)**${br:+ ($br)}: $c new $mode since $since. We took: $why."
      printf '%s\n' "$rows" | head -15
      [ "$c" -gt 15 ] && echo "  - and $((c - 15)) more"
    else
      echo "- $repo${br:+ ($br)}: nothing new since $since"
    fi
  done
  echo
  echo "After studying one, set its \`studied\` date in lamplight/ci/watch.json so it drops off this list."
} > "$out"
[ "$found" = 1 ] && echo "result=new" || echo "result=none"
