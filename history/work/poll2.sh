set +e
h=$(curl -s -m 3 -o /dev/null -w "%{http_code}" http://127.0.0.1:30000/health); echo "health=$h"
grep -E "max_total_num_tokens|#tokens:" /data/logs/sglang_nextn.log | tail -3
grep -iE "error|traceback|assertionerror|runtimeerror" /data/logs/sglang_nextn.log | tail -4
tail -3 /data/logs/sglang_nextn.log
