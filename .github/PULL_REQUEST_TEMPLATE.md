## Summary
- Briefly describe what this PR changes and why.

## Area Owned
- [ ] `vision_engine/` / `configs/`
- [ ] `backend/` / `infra/`
- [ ] `frontend/`
- [ ] `docs/` / `docs/design/`

## Pre-Merge Checklist
- [ ] Branch created from latest `main` (`feat/...` or `fix/...`).
- [ ] Backend/Vision tests pass locally (`pytest`).
- [ ] Verified in Swagger (`http://localhost:8000/docs`) or Vite UI (`http://localhost:5173`).
- [ ] Confirmed **zero** `.env`, weights (`*.pt`, `*.engine`), videos, datasets, `outputs/`, or `node_modules/` are staged (`git status`).
