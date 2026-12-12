cd /home/user
CK='{"casimir_tau_s":3600,"zeta_hyper_scale":0.5,"conservation":["mass"],"column_physics":{"bl_scalars":false,"convection":false,"condensation":false,"radiation":false,"newtonian":true,"newtonian_ref":"climatology"}}'
python -I N-core/scripts/kalman_graph_refresh.py --reuse runs/kalman_graph --out runs/kalman_graph_v2 \
  --hybrid v4=runs/daily_v4/checkpoint.pt --core-kw "$CK" > runs/kalman_graph_v2/run.log 2>&1
echo "done rc=$?" >> runs/kalman_graph_v2/run.log
