#!/usr/bin/env bash
# Copies one folder from the PVC to data/<folder>, one file at a time.
# Each file is checked against its checksum on the PVC. A file that is
# already complete is skipped, so after a dropped connection, run it again
# and it continues where it stopped.
#
# Usage: deployment/fetch_results.sh runs-tinystories
set -euo pipefail

folder="${1:?Usage: $0 <folder on the PVC, for example runs-tinystories>}"
pod=jules-gpt-results
target="data/$folder"

# the results pod sleeps for an hour and then ends; an ended pod cannot be used
if [ "$(kubectl get pod "$pod" -o jsonpath='{.status.phase}' 2>/dev/null)" = Succeeded ]; then
  kubectl delete pod "$pod"
fi
kubectl apply -f deployment/results-pod.yml
kubectl wait --for=condition=Ready "pod/$pod" --timeout=5m

sums=$(mktemp)
trap 'rm -f "$sums"' EXIT
kubectl exec "$pod" -- sh -c "cd /data/$folder && find . -type f -exec md5sum {} +" > "$sums"
total=$(wc -l < "$sums")
echo "$total files in /data/$folder"

copied=0
skipped=0
failed=()
while read -r sum path; do
  file="${path#./}"
  local_file="$target/$file"
  if [ -f "$local_file" ] && [ "$(md5sum "$local_file" | cut -d' ' -f1)" = "$sum" ]; then
    skipped=$((skipped + 1))
    continue
  fi
  echo "Copying $file"
  mkdir -p "$(dirname "$local_file")"
  # --retries continues a dropped copy instead of failing at once
  if kubectl cp --retries=20 "$pod:/data/$folder/$file" "$local_file" </dev/null \
    && [ "$(md5sum "$local_file" | cut -d' ' -f1)" = "$sum" ]; then
    copied=$((copied + 1))
  else
    failed+=("$file")
  fi
done < "$sums"

echo "Copied $copied, skipped $skipped (already complete), failed ${#failed[@]} of $total files to $target"
if [ "${#failed[@]}" -gt 0 ]; then
  printf '  failed: %s\n' "${failed[@]}"
  echo "Run the script again to retry them. The results pod stays up."
  exit 1
fi
kubectl delete pod "$pod"
