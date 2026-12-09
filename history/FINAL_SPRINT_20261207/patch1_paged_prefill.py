
        # === PATCH: Zero-Copy Paged Sparse Prefill (kills 3.5 TB O(L^2) pack_qsa_prefill_kv!) ===
        k_buf = pool.layer_router.read(layer.layer_id).key()
        v_buf = pool.layer_router.read(layer.layer_id).value()
        if (
            os.environ.get("QWEN4_QSA_PAGED_PREFILL", "1") == "1"
            and save_kv_cache
            and q.is_cuda
            and k_buf.dtype != torch.float4_e2m1fn_x2
        ):
            metadata = self._resolve_metadata(forward_batch)
            slot_table = (
                metadata.token_slot_table
                if self._kv_shard_pool is None
                else metadata.kv_shard_slot_table
            )
            # 先在离线单测核对 sparse_gqa_paged_prefill_triton 签名，确保与 L1784 一致
            output = sparse_gqa_paged_prefill_triton(
                q.contiguous(),
                k_buf,
                v_buf,
                slot_table[: len(sequence_lens)],
                topk_indices,
                cu_seqlens_q,
                sequence_lens_tensor,
                layer.scaling,
                max_q=max(extend_lens, default=1),
            )
            return self._pad_extend_output(output, num_output_rows)