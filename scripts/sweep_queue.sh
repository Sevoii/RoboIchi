#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Remaining sweeps in WSL, torch.compile on, daytime limits. usage: scripts/sweep_queue.sh RUN... (run in WSL; gate_* runs need the wp/moegate options)
cd ~/RoboIchi && . .venv/bin/activate
IDX=$HOME/RoboIchi/data/index/games.npz
COMMON=(--set model.core_ffn=\"moe\" --set train.compile=true --set system.low_priority=true --set system.torch_threads=4
        --set data.index_path=\"$IDX\"
        --set loss.w_next_kind=0.1 --set loss.w_next_actor=0.04 --set loss.w_next_tile=0.04 --set loss.w_tenpai=0.1
        --set loss.w_waits=0.1 --set loss.w_shanten=0.1 --set loss.w_outcome=0.1)
PROXY=(--config configs/proxy.toml --set train.tokens_per_step=32768 --set train.max_steps=3051 --set train.eval_every=305
       --set train.ckpt_every=3051 --set optim.warmup_steps=305 --set optim.lr_adamw=4e-3 --set optim.lr_muon=4e-3)
run() { name=$1; shift; echo "$(date +%T) start $name"
  python -u -m roboichi.train.pretrain --name sweep_$name "${COMMON[@]}" "$@" > runs/sweep_$name.log 2>&1
  echo "$(date +%T) end $name rc=$? $(grep 'eval step' runs/sweep_$name.log | tail -1)"; }
# gate_b (main architecture since 2026-12-07); NIGHT=1 lifts the daytime limits
GB=(--set model.moe_gate=\"sigmoid_norm\" --set model.moe_top_k=4 --set model.n_experts=32 --set model.moe_expert_div=4
    --set moe.balance=\"bias\" --set moe.bias_update=0.02 --set moe.router_optimizer=\"adamw\" --set moe.router_wd=0.0 --set loss.w_z=1e-4)
[ "$NIGHT" = 1 ] && COMMON+=(--set system.low_priority=false --set system.torch_threads=8)
mkdir -p runs
for r in "$@"; do case $r in
  base_lr2) run base_lr2 --config configs/base.toml --set optim.lr_adamw=2e-3 --set optim.lr_muon=2e-3 \
      --set train.tokens_per_step=65536 --set train.max_steps=650 --set train.eval_every=65 --set train.ckpt_every=650 \
      --set optim.warmup_steps=65 --set train.max_minutes=40 ;;
  base_lr1) run base_lr1 --config configs/base.toml --set optim.lr_adamw=1e-3 --set optim.lr_muon=1e-3       --set train.tokens_per_step=65536 --set train.max_steps=650 --set train.eval_every=65 --set train.ckpt_every=650       --set optim.warmup_steps=65 --set train.max_minutes=40 ;;
  moe_e) run moe_e "${PROXY[@]}" --set moe.router_optimizer=\"adamw\" --set moe.router_wd=0 --set moe.balance=\"bias\" --set moe.bias_update=0.02 ;;
  moe_a) run moe_a "${PROXY[@]}" ;;
  gate_a) run gate_a "${PROXY[@]}" --set model.moe_gate=\"sigmoid\" --set model.moe_top_k=1 --set model.n_experts=8 --set moe.balance=\"bias\" --set moe.bias_update=0.02 --set moe.router_optimizer=\"adamw\" --set moe.router_wd=0.0 --set loss.w_z=1e-4 ;;
  gb_score) run gb_score "${PROXY[@]}" "${GB[@]}" --set model.moe_bias_space=\"score\" ;;   # control on current code
  gb_logit) run gb_logit "${PROXY[@]}" "${GB[@]}" --set model.moe_bias_space=\"logit\" ;;   # tuning_results §10.1 fix
  gb_logit_u002) run gb_logit_u002 "${PROXY[@]}" "${GB[@]}" --set model.moe_bias_space=\"logit\" --set moe.bias_update=0.002 ;;  # §10.3 (a)
  gb_nobal) run gb_nobal "${PROXY[@]}" "${GB[@]}" --set model.moe_bias_space=\"logit\" --set moe.bias_update=0.0 ;;             # §10.3 (b)
  gb_top2_u002) run gb_top2_u002 "${PROXY[@]}" "${GB[@]}" --set model.moe_bias_space=\"logit\" --set moe.bias_update=0.002       --set model.moe_top_k=2 ;;                                                                                               # §10.3 (c)
  dense) run dense "${PROXY[@]}" --set model.n_experts=1 --set model.moe_top_k=1 --set model.moe_gate=\"softmax\"       --set model.moe_expert_div=1 --set loss.w_z=0.0 ;;   # dense looped core (same active FFN width as gate_b), §10.4
  dense_core) run dense_core "${PROXY[@]}" --set model.core_ffn=\"dense\" ;;   # real dense core (plain SwiGLU, no router); the case "dense" is the n_experts=1 MoE path
  base_dense_core) run base_dense_core --config configs/base.toml --set model.core_ffn=\"dense\" --set optim.lr_adamw=2e-3 --set optim.lr_muon=2e-3 --set train.tokens_per_step=65536 --set train.max_steps=650 --set train.eval_every=65 --set train.ckpt_every=650 --set optim.warmup_steps=65 --set train.ema_decay=0.0 --set train.max_minutes=75 ;;
  base_dense) run base_dense --config configs/base.toml --set model.n_experts=1 --set model.moe_top_k=1       --set model.moe_gate=\"softmax\" --set model.moe_expert_div=1 --set model.moe_bias_space=\"score\"       --set moe.balance=\"loss\" --set loss.w_z=0.0 --set loss.w_lb=0.0       --set optim.lr_adamw=2e-3 --set optim.lr_muon=2e-3 --set train.tokens_per_step=65536 --set train.max_steps=650       --set train.eval_every=65 --set train.ckpt_every=650 --set optim.warmup_steps=65 --set train.ema_decay=0.0       --set train.max_minutes=75 ;;
  base_gb_logit) run base_gb_logit --config configs/base.toml "${GB[@]}" --set model.moe_bias_space=\"logit\"       --set optim.lr_adamw=2e-3 --set optim.lr_muon=2e-3 --set train.tokens_per_step=65536 --set train.max_steps=650       --set train.eval_every=65 --set train.ckpt_every=650 --set optim.warmup_steps=65 --set train.ema_decay=0.0       --set train.max_minutes=75 ;;
  gate_b) run gate_b "${PROXY[@]}" --set model.moe_gate=\"sigmoid_norm\" --set model.moe_top_k=4 --set model.n_experts=32 --set model.moe_expert_div=4 --set model.moe_route_scale=1.0 --set moe.balance=\"bias\" --set moe.bias_update=0.02 --set moe.router_optimizer=\"adamw\" --set moe.router_wd=0.0 --set loss.w_z=1e-4 ;;
  moe_b) run moe_b "${PROXY[@]}" --set moe.router_optimizer=\"adamw\" --set moe.router_wd=0 ;;
  moe_c) run moe_c "${PROXY[@]}" --set loss.w_lb=0.001 ;;
  moe_d) run moe_d "${PROXY[@]}" --set moe.balance=\"bias\" --set moe.bias_update=0.02 ;;
  gate_b_ls) run gate_b_ls "${PROXY[@]}" "${GB[@]}" --set loss.label_smoothing=0.1 ;;
  gate_b_ema) run gate_b_ema "${PROXY[@]}" "${GB[@]}" --set train.ema_decay=0.998 ;;
  base_gate_b) run base_gate_b --config configs/base.toml "${GB[@]}" --set optim.lr_adamw=2e-3 --set optim.lr_muon=2e-3       --set train.tokens_per_step=65536 --set train.max_steps=650 --set train.eval_every=65 --set train.ckpt_every=650       --set optim.warmup_steps=65 --set train.max_minutes=60 ;;
  *) echo "unknown $r" ;;
esac; done
echo QUEUE_DONE
