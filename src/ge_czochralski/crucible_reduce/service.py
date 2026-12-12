"""Service facade for deterministic cross-shard microbatch reduction."""

from __future__ import annotations

from typing import Sequence

from ge_czochralski.dopant_norm.contracts import NormalizedFrame, ScalingBaseline
from ge_czochralski.dopant_norm.service import DopantNormService
from ge_czochralski.puller_intake.contracts import MicrobatchFrame

from .contracts import ReducedShardSummary, ShardFoldBlock
from .decimal_fold import (
    empty_channel_state,
    finalize_fold_block,
    fold_normalized_points,
    merge_channel_states,
    merge_xor_hex,
)


class CrucibleReduceService:
    """Reduces normalized microbatch frames with bit-identical order/shard invariance."""

    def __init__(self, norm_service: DopantNormService | None = None) -> None:
        self._norm_service = norm_service or DopantNormService()

    def fold_frame(self, frame: NormalizedFrame) -> ShardFoldBlock:
        """Reduce a single normalized microbatch frame into a mergeable fold block."""
        return fold_normalized_points(
            points=frame.points,
            ingot_id=frame.ingot_id,
            rule_version=frame.rule_version,
            shard_id=frame.frame_id,
        )

    def merge_blocks(self, blocks: Sequence[ShardFoldBlock]) -> ShardFoldBlock:
        """Associatively combine shard fold blocks across microbatches or furnace zones."""
        if not blocks:
            raise ValueError("Cannot merge an empty sequence of ShardFoldBlock")
        ingot_id = blocks[0].ingot_id
        rule_version = blocks[0].rule_version
        for blk in blocks[1:]:
            if blk.ingot_id != ingot_id:
                raise ValueError(f"Mixed ingot_id in merge: {blk.ingot_id} != {ingot_id}")
            if blk.rule_version != rule_version:
                raise ValueError(
                    f"Mixed rule_version in merge: {blk.rule_version} != {rule_version}"
                )
        acc = ShardFoldBlock(
            ingot_id=ingot_id,
            rule_version=rule_version,
            shard_id=f"{ingot_id}:merged:{len(blocks)}",
            valid_count=0,
            masked_count=0,
            oxygen=empty_channel_state(),
            carbon=empty_channel_state(),
            temp_k=empty_channel_state(),
            log_oc=empty_channel_state(),
            flux=empty_channel_state(),
            canonical_key_xor="0" * 32,
        )
        for blk in blocks:
            acc = ShardFoldBlock(
                ingot_id=ingot_id,
                rule_version=rule_version,
                shard_id=acc.shard_id,
                valid_count=acc.valid_count + blk.valid_count,
                masked_count=acc.masked_count + blk.masked_count,
                oxygen=merge_channel_states(acc.oxygen, blk.oxygen),
                carbon=merge_channel_states(acc.carbon, blk.carbon),
                temp_k=merge_channel_states(acc.temp_k, blk.temp_k),
                log_oc=merge_channel_states(acc.log_oc, blk.log_oc),
                flux=merge_channel_states(acc.flux, blk.flux),
                canonical_key_xor=merge_xor_hex(acc.canonical_key_xor, blk.canonical_key_xor),
            )
        return acc

    def reduce_normalized_frames(
        self,
        frames: Sequence[NormalizedFrame],
        ingot_id: str,
        rule_version: str,
    ) -> ReducedShardSummary:
        """Fold and finalize a sequence of normalized frames into an aligned summary."""
        if not frames:
            empty_blk = ShardFoldBlock(
                ingot_id=ingot_id,
                rule_version=rule_version,
                shard_id=f"{ingot_id}:empty",
                valid_count=0,
                masked_count=0,
                oxygen=empty_channel_state(),
                carbon=empty_channel_state(),
                temp_k=empty_channel_state(),
                log_oc=empty_channel_state(),
                flux=empty_channel_state(),
                canonical_key_xor="0" * 32,
            )
            return finalize_fold_block(empty_blk)
        blocks = [self.fold_frame(frame) for frame in frames]
        merged = self.merge_blocks(blocks)
        return finalize_fold_block(merged)

    def normalize_and_reduce(
        self,
        raw_frames: Sequence[MicrobatchFrame],
        baseline: ScalingBaseline,
        ingot_id: str,
    ) -> ReducedShardSummary:
        """End-to-end helper normalizing raw frames and returning their deterministic summary."""
        normalized = self._norm_service.normalize_frames(raw_frames, baseline)
        return self.reduce_normalized_frames(normalized, ingot_id, baseline.rule_version)
