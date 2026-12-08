#!/usr/bin/env bash
# HiSAF / LOOP -- clear the leftovers of earlier working sessions:
#   [A] session hand-over notes          docs/HANDOVER_V61_20260827.md, PROJECT_TREE_*.txt, .gitignore.bak.*, empty checkpoints/
#   [B] git-TRACKED patch backups        *.cambak *.v6bak *.v61bak *.qvbak *.ttbak *.k2bak *.ocbak *.prbak *.sgbak *.vpbak
#                                        *.c17bak *.s17bak *.pre_rollback.* *.p1keep *.bak2.<stamp>      (28 files, removed with git rm)
#   [C] untracked patch backups          *.bak, *.bak.<stamp>                                              (~190 files)
#   [D] caches                           __pycache__/ (outside third_party), source/hisaf/hisaf.egg-info/ (rebuilt by any editable install)
#   [E] Isaac Lab template leftovers     .dockerignore .pre-commit-config.yaml .gitattributes
#                                        source/hisaf/docs/CHANGELOG.rst source/hisaf/hisaf/ui_extension_example.py
#                                        source/hisaf/hisaf/learning/models/README.txt (describes the retired gru/lstm family)
#                                        scripts/setup_project_dependencies.sh + requirements/ + scripts/hisaf/verify_project_dependencies.py
#                                        (pre-uv conda installer; replaced by scripts/setup/01_setup_isaaclab3_env.sh)
#   opt-in (default KEEP)                .vscode/ (INCLUDE_VSCODE=1), ../notes/ (INCLUDE_NOTES_DIR=1), ../deploy/*.bak* (INCLUDE_DEPLOY_BAKS=1)
#
# Nothing is ever deleted in place: every item is first copied (relative path preserved) into
#   <TRASH_ROOT>/<stamp>/repo/...       and verified byte-for-byte, and only then removed from the
# repository (git rm for tracked files, rm for the rest).  The trash dir is purged in a separate,
# explicit step.  Never touches .git/, third_party/, outputs/, logs/, release/, archive/.
#
# Usage (run from anywhere):
#   bash scripts/setup/04_cleanup_session_leftovers.sh                  # MODE=list : print the manifest, touch nothing
#   MODE=move  bash scripts/setup/04_cleanup_session_leftovers.sh       # copy to trash -> verify -> git rm / rm ; prints the commit command
#   MODE=purge TRASH_DIR=/mnt/ssd2/HiSAF/trash/<stamp> bash scripts/setup/04_cleanup_session_leftovers.sh   # rm -rf that trash dir (+ its .tar.gz)
#   MODE=fixmodes bash scripts/setup/04_cleanup_session_leftovers.sh    # optional: chmod +x every tracked *.sh (lost through file copies)
#
# Env-var parameters:
#   MODE                 list | move | purge | fixmodes        (default list)
#   TRASH_ROOT           default /mnt/ssd2/HiSAF/trash (when /mnt/ssd2 exists) else <HISAF_ROOT>/../hisaf_trash
#   TRASH_DIR            purge only: the exact trash dir to delete (must live under TRASH_ROOT and hold MANIFEST.txt)
#   KEEP                 space-separated repo-relative paths to leave alone, e.g. KEEP=".gitattributes scripts/hisaf/verify_project_dependencies.py"
#   INCLUDE_VSCODE       1 = also remove .vscode/ (Isaac Lab template VS Code helper, incl. tracked .vscode/.gitignore)   default 0
#   INCLUDE_NOTES_DIR    1 = also move <HISAF_ROOT>/../notes (design notes of 2026-10-03)                               default 0
#   INCLUDE_DEPLOY_BAKS  1 = also move *.bak* under <HISAF_ROOT>/../deploy (real-robot deploy patch backups)            default 0
#   TAG                  move: 1 = create local git tag pre-cleanup-<stamp> before removing tracked files              default 1
#   TARBALL              move: 1 = also pack the trash dir into <TRASH_DIR>.tar.gz                                     default 1
#   GIT_COMMIT           move: 1 = commit the staged removals (+ .gitignore, the v8 env comment, this script)           default 0
#   HISAF_LOG_ROOT       default /mnt/ssd2/HiSAF/logs (when /mnt/ssd2 exists) else <HISAF_ROOT>/logs
#
# Log: <HISAF_LOG_ROOT>/cleanup/04_cleanup_<MODE>_<stamp>.log ; manifest copy: <TRASH_DIR>/MANIFEST.txt
set -euo pipefail

MODE="${MODE:-list}"
HISAF_ROOT="${HISAF_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
STAMP="$(date +%Y%m%d_%H%M%S)"
KEEP="${KEEP:-}"
INCLUDE_VSCODE="${INCLUDE_VSCODE:-0}"
INCLUDE_NOTES_DIR="${INCLUDE_NOTES_DIR:-0}"
INCLUDE_DEPLOY_BAKS="${INCLUDE_DEPLOY_BAKS:-0}"
TAG="${TAG:-1}"
TARBALL="${TARBALL:-1}"
GIT_COMMIT="${GIT_COMMIT:-0}"

if [ -z "${TRASH_ROOT:-}" ]; then
  if [ -d /mnt/ssd2 ]; then TRASH_ROOT=/mnt/ssd2/HiSAF/trash; else TRASH_ROOT="$(cd "$HISAF_ROOT/.." && pwd)/hisaf_trash"; fi
fi
if [ -z "${HISAF_LOG_ROOT:-}" ]; then
  if [ -d /mnt/ssd2 ]; then HISAF_LOG_ROOT=/mnt/ssd2/HiSAF/logs; else HISAF_LOG_ROOT="$HISAF_ROOT/logs"; fi
fi

# ---------------------------------------------------------------- sanity: we are inside the HiSAF repo
case "$MODE" in list|move|purge|fixmodes) ;; *) echo "[cleanup][ERROR] MODE must be list|move|purge|fixmodes (got '$MODE')" >&2; exit 2;; esac
if [ ! -d "$HISAF_ROOT/.git" ] || [ ! -f "$HISAF_ROOT/source/hisaf/pyproject.toml" ]; then
  echo "[cleanup][ERROR] $HISAF_ROOT does not look like the HiSAF repository (.git + source/hisaf/pyproject.toml expected)" >&2
  exit 2
fi
case "$HISAF_ROOT" in /|"$HOME"|"$HOME"/) echo "[cleanup][ERROR] refusing to operate on $HISAF_ROOT" >&2; exit 2;; esac
cd "$HISAF_ROOT"
PARENT_DIR="$(cd .. && pwd)"

mkdir -p "$HISAF_LOG_ROOT/cleanup"
LOG="$HISAF_LOG_ROOT/cleanup/04_cleanup_${MODE}_${STAMP}.log"
exec > >(tee -a "$LOG") 2>&1
echo "===== HiSAF cleanup  mode=$MODE  $(date)  root=$HISAF_ROOT  log=$LOG"

# never touched, whatever the patterns say (repo-relative top-level dirs)
PROTECTED_TOP=(.git third_party outputs logs release archive)

is_protected() {   # $1 repo-relative path
  local p="$1" t
  case "$p" in /*|../*|*/../*|*/..|..) return 0;; esac
  for t in "${PROTECTED_TOP[@]}"; do
    case "$p" in "$t"|"$t"/*) return 0;; esac
  done
  return 1
}

# ---------------------------------------------------------------- git index lookup
declare -A TRACKED=()
while IFS= read -r -d '' f; do TRACKED["$f"]=1; done < <(git ls-files -z)
is_tracked() { [ -n "${TRACKED[$1]:-}" ]; }
dir_has_tracked() { [ -n "$(git ls-files -- "$1" 2>/dev/null)" ]; }   # (no head/grep -q: SIGPIPE + pipefail would lie)

# ---------------------------------------------------------------- manifest (ordered, de-duplicated)
declare -A SEEN=()
declare -a ITEMS=()        # "<group>|<kind>|<path>"   kind = file | dir | xfile | xdir  (x = outside the repo, absolute path)
declare -A KEEPSET=()
for k in $KEEP; do k="${k#./}"; k="${k%/}"; KEEPSET["$k"]=1; done

add_item() {   # $1 group  $2 kind  $3 path
  local g="$1" k="$2" p="$3"
  p="${p#./}"
  case "$k" in
    file|dir)
      p="${p%/}"
      if is_protected "$p"; then echo "[cleanup][SKIP] protected path never touched: $p"; return; fi
      [ -n "${KEEPSET[$p]:-}" ] && { echo "[cleanup][KEEP] $p"; return; }
      [ -e "$p" ] || return 0
      [ "$k" = file ] && [ ! -f "$p" ] && { echo "[cleanup][SKIP] not a regular file: $p"; return; }
      [ "$k" = dir ] && [ ! -d "$p" ] && { echo "[cleanup][SKIP] not a directory: $p"; return; }
      ;;
    xfile|xdir)
      case "$p" in "$PARENT_DIR"/*) ;; *) echo "[cleanup][SKIP] outside-repo item must live under $PARENT_DIR: $p"; return;; esac
      case "$p" in "$HISAF_ROOT"/*) echo "[cleanup][SKIP] $p is inside the repo; use a repo-relative item"; return;; esac
      [ -e "$p" ] || return 0
      ;;
  esac
  [ -n "${SEEN[$p]:-}" ] && return 0
  SEEN["$p"]=1
  ITEMS+=("$g|$k|$p")
}

# [A] session notes / leftovers
add_item A file docs/HANDOVER_V61_20260827.md
for f in PROJECT_TREE_*.txt; do [ -e "$f" ] && add_item A file "$f"; done
for f in .gitignore.bak.*; do [ -e "$f" ] && add_item A file "$f"; done
if [ -d checkpoints ] && [ -z "$(ls -A checkpoints)" ]; then add_item A dir checkpoints; fi   # empty leftover dir

# [B]+[C] patch backups by basename pattern (whole repo minus the protected dirs)
BAK_PRUNE=( -path ./.git -o -path ./third_party -o -path ./outputs -o -path ./logs -o -path ./release -o -path ./archive )
while IFS= read -r -d '' f; do
  if is_tracked "$f"; then add_item B file "$f"; else add_item C file "$f"; fi
done < <(find . \( "${BAK_PRUNE[@]}" \) -prune -o -type f \
          \( -name '*.bak' -o -name '*.bak.*' -o -name '*.bak[0-9]*' -o -name '*.*bak' \
             -o -name '*.pre_rollback.*' -o -name '*.p1keep' -o -name '*.orig' -o -name '*.rej' -o -name '*~' \) \
          -printf '%P\0' | sort -z)

# [D] caches
while IFS= read -r -d '' d; do add_item D dir "$d"; done \
  < <(find . \( "${BAK_PRUNE[@]}" \) -prune -o -type d \( -name __pycache__ -o -name '*.egg-info' \) -printf '%P\0' -prune | sort -z)

# [E] Isaac Lab template leftovers / pre-uv installer
for f in .dockerignore .pre-commit-config.yaml .gitattributes \
         source/hisaf/docs/CHANGELOG.rst source/hisaf/hisaf/ui_extension_example.py \
         source/hisaf/hisaf/learning/models/README.txt \
         scripts/setup_project_dependencies.sh scripts/hisaf/verify_project_dependencies.py; do
  add_item E file "$f"
done
add_item E dir requirements

# opt-in groups
[ "$INCLUDE_VSCODE" = 1 ] && add_item V dir .vscode
[ "$INCLUDE_NOTES_DIR" = 1 ] && add_item N xdir "$PARENT_DIR/notes"
if [ "$INCLUDE_DEPLOY_BAKS" = 1 ] && [ -d "$PARENT_DIR/deploy" ]; then
  while IFS= read -r -d '' f; do add_item P xfile "$f"; done \
    < <(find "$PARENT_DIR/deploy" -type f \( -name '*.bak' -o -name '*.bak.*' -o -name '*.bak[0-9]*' \) -print0 | sort -z)
fi

# ---------------------------------------------------------------- print the manifest
item_bytes() { if [ -d "$1" ]; then du -sb -- "$1" | cut -f1; else stat -c %s -- "$1"; fi; }
group_name() {
  case "$1" in
    A) echo "[A] session notes / leftovers";;            B) echo "[B] git-tracked patch backups (git rm)";;
    C) echo "[C] untracked patch backups";;              D) echo "[D] caches (__pycache__, egg-info)";;
    E) echo "[E] Isaac Lab template leftovers / pre-uv installer";;
    V) echo "[opt] .vscode/ (INCLUDE_VSCODE=1)";;        N) echo "[opt] ../notes (INCLUDE_NOTES_DIR=1)";;
    P) echo "[opt] ../deploy/*.bak* (INCLUDE_DEPLOY_BAKS=1)";;
  esac
}
TOTAL=0; N_TRACKED=0; N_ITEMS=${#ITEMS[@]}
MANIFEST_TMP="$(mktemp)"
for g in A B C D E V N P; do
  n=0
  for it in "${ITEMS[@]}"; do [ "${it%%|*}" = "$g" ] && n=$((n+1)); done
  [ "$n" -eq 0 ] && continue
  echo; echo "----- $(group_name "$g")  ($n items)"
  for it in "${ITEMS[@]}"; do
    IFS='|' read -r ig ik ip <<< "$it"
    [ "$ig" = "$g" ] || continue
    b=$(item_bytes "$ip"); TOTAL=$((TOTAL+b))
    t=untracked
    if [ "$ik" = file ] && is_tracked "$ip"; then t=tracked; N_TRACKED=$((N_TRACKED+1)); fi
    if [ "$ik" = dir ] && dir_has_tracked "$ip"; then t="dir+tracked"; N_TRACKED=$((N_TRACKED+1)); fi
    [ "$ik" = xfile ] || [ "$ik" = xdir ] && t=outside-repo
    printf '  %-12s %-11s %9d  %s\n' "$ik" "$t" "$b" "$ip"
    printf '%s\t%s\t%s\t%s\t%s\n' "$g" "$ik" "$t" "$b" "$ip" >> "$MANIFEST_TMP"
  done
done
echo
echo "===== $N_ITEMS items, $((TOTAL/1024)) KiB in total, $N_TRACKED of them tracked by git (will be git rm'ed)"
echo "      trash root: $TRASH_ROOT   (this run would use $TRASH_ROOT/$STAMP)"
echo "      kept on purpose: outputs/handback/ (paper data ledger), release/, archive/, tools/, deploy/, third_party/, configs/eval/*"

# ---------------------------------------------------------------- modes
if [ "$MODE" = list ]; then
  echo "===== MODE=list: nothing touched. Re-run with MODE=move to carry this manifest out."
  rm -f "$MANIFEST_TMP"; exit 0
fi

if [ "$MODE" = fixmodes ]; then
  n=0
  while IFS= read -r -d '' f; do
    chmod +x -- "$f"; git update-index --chmod=+x -- "$f"; n=$((n+1))
  done < <(git ls-files -z -- '*.sh')
  echo "===== MODE=fixmodes: $n tracked *.sh files are executable again (staged; commit with: git commit -m 'Restore executable bits on shell scripts')"
  rm -f "$MANIFEST_TMP"; exit 0
fi

if [ "$MODE" = purge ]; then
  rm -f "$MANIFEST_TMP"
  : "${TRASH_DIR:?MODE=purge needs TRASH_DIR=<trash dir to delete>}"
  TRASH_DIR="${TRASH_DIR%/}"
  case "$TRASH_DIR" in "$TRASH_ROOT"/*) ;; *) echo "[cleanup][ERROR] TRASH_DIR must live under $TRASH_ROOT" >&2; exit 2;; esac
  case "$TRASH_DIR" in *..*) echo "[cleanup][ERROR] TRASH_DIR must not contain '..'" >&2; exit 2;; esac
  [ -f "$TRASH_DIR/MANIFEST.txt" ] || { echo "[cleanup][ERROR] $TRASH_DIR has no MANIFEST.txt -- not a trash dir of this script" >&2; exit 2; }
  echo "===== MODE=purge: deleting $TRASH_DIR ($(du -sh "$TRASH_DIR" | cut -f1)) and ${TRASH_DIR}.tar.gz"
  rm -rf -- "$TRASH_DIR"
  rm -f -- "${TRASH_DIR}.tar.gz"
  echo "===== purged."
  exit 0
fi

# ---------------------------------------------------------------- MODE=move
[ "$N_ITEMS" -gt 0 ] || { echo "===== nothing to move."; rm -f "$MANIFEST_TMP"; exit 0; }
TRASH_DIR="$TRASH_ROOT/$STAMP"
mkdir -p "$TRASH_DIR/repo"
{
  echo "# HiSAF cleanup manifest  $(date)  repo=$HISAF_ROOT  HEAD=$(git rev-parse --short HEAD 2>/dev/null || echo none)"
  echo "# group<TAB>kind<TAB>tracked<TAB>bytes<TAB>path   (repo items are relative to the repo root and stored under repo/, outside items under external/<abs path>)"
  cat "$MANIFEST_TMP"
} > "$TRASH_DIR/MANIFEST.txt"
rm -f "$MANIFEST_TMP"

# 1) copy everything (relative path preserved) ...
echo; echo "===== [1/4] copying $N_ITEMS items into $TRASH_DIR"
for it in "${ITEMS[@]}"; do
  IFS='|' read -r ig ik ip <<< "$it"
  case "$ik" in
    file|dir) cp -a --parents -- "$ip" "$TRASH_DIR/repo/";;
    xfile|xdir) mkdir -p "$TRASH_DIR/external"; cp -a --parents -- "$ip" "$TRASH_DIR/external/";;
  esac
done

# 2) ... verify byte-for-byte before anything is removed
echo "===== [2/4] verifying the copies"
BAD=0
for it in "${ITEMS[@]}"; do
  IFS='|' read -r ig ik ip <<< "$it"
  case "$ik" in
    file) cmp -s -- "$ip" "$TRASH_DIR/repo/$ip" || { echo "[cleanup][ERROR] copy mismatch: $ip"; BAD=1; };;
    dir)  diff -rq -- "$ip" "$TRASH_DIR/repo/$ip" >/dev/null || { echo "[cleanup][ERROR] copy mismatch: $ip"; BAD=1; };;
    xfile) cmp -s -- "$ip" "$TRASH_DIR/external$ip" || { echo "[cleanup][ERROR] copy mismatch: $ip"; BAD=1; };;
    xdir)  diff -rq -- "$ip" "$TRASH_DIR/external$ip" >/dev/null || { echo "[cleanup][ERROR] copy mismatch: $ip"; BAD=1; };;
  esac
done
if [ "$BAD" -ne 0 ]; then
  echo "[cleanup][ABORT] verification failed; nothing was removed. The partial copy is left in $TRASH_DIR for inspection."
  exit 1
fi
echo "      all copies verified."

# 3) safety tag, then remove from the repository
if [ "$TAG" = 1 ] && git rev-parse -q --verify HEAD >/dev/null; then
  git tag "pre-cleanup-$STAMP" && echo "===== [3/4] git tag pre-cleanup-$STAMP created (local; push with: git push origin pre-cleanup-$STAMP)"
else
  echo "===== [3/4] (no git tag)"
fi
echo "      removing from the repository"
N_GITRM=0; N_RM=0
for it in "${ITEMS[@]}"; do
  IFS='|' read -r ig ik ip <<< "$it"
  case "$ik" in
    file)
      if is_tracked "$ip"; then git rm -q -f -- "$ip"; N_GITRM=$((N_GITRM+1)); else rm -f -- "$ip"; N_RM=$((N_RM+1)); fi;;
    dir)
      if dir_has_tracked "$ip"; then git rm -q -r -f -- "$ip"; N_GITRM=$((N_GITRM+1)); fi
      rm -rf -- "$ip"; N_RM=$((N_RM+1));;
    xfile) rm -f -- "$ip"; N_RM=$((N_RM+1));;
    xdir)  rm -rf -- "$ip"; N_RM=$((N_RM+1));;
  esac
done
# directories that only held removed items
for d in docs source/hisaf/docs checkpoints; do
  [ -d "$d" ] && [ -z "$(ls -A -- "$d")" ] && rmdir -- "$d" && echo "      rmdir empty $d/"
done
echo "      removed: $N_GITRM git rm (staged), $N_RM plain rm"

# 4) tarball + status
if [ "$TARBALL" = 1 ]; then
  tar -czf "${TRASH_DIR}.tar.gz" -C "$TRASH_ROOT" "$STAMP"
  echo "===== [4/4] trash: $TRASH_DIR  ($(du -sh "$TRASH_DIR" | cut -f1))  tarball: ${TRASH_DIR}.tar.gz ($(du -sh "${TRASH_DIR}.tar.gz" | cut -f1))"
else
  echo "===== [4/4] trash: $TRASH_DIR  ($(du -sh "$TRASH_DIR" | cut -f1))"
fi
echo
echo "----- git status (short) after the move (first 40 lines):"
git status --short | sed -n '1,40p'      # sed reads to EOF -> no SIGPIPE under pipefail
echo
COMMIT_MSG="Remove session hand-over notes, patch backups and template leftovers"
if [ "$GIT_COMMIT" = 1 ]; then
  git add -- .gitignore scripts/setup/04_cleanup_session_leftovers.sh \
              source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_v8_env.py 2>/dev/null || true
  git commit -q -m "$COMMIT_MSG" && echo "===== committed: $(git log --oneline -1)"
else
  echo "===== next (the removals are already staged):"
  echo "  git add .gitignore scripts/setup/04_cleanup_session_leftovers.sh source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_v8_env.py"
  echo "  git commit -m '$COMMIT_MSG' && git push"
fi
echo "===== when you are sure nothing is missing:"
echo "  MODE=purge TRASH_DIR=$TRASH_DIR bash scripts/setup/04_cleanup_session_leftovers.sh"
echo "===== done $(date)  log: $LOG"
