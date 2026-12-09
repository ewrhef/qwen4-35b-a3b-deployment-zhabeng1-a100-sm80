set +e
cd /data/control/post_recover_20261206
for f in RUNTIME_STATE.txt MODEL_SIZES.txt ARTIFACTS.txt QAPI_SHA.txt native_experts.txt MANIFEST.sha256 fetch_official.sh fetch_engine.sh fetch_model.sh get_loop.sh boot_loop3.sh prep.log; do
  echo "########## $f ##########"; cat "$f"; echo
done
