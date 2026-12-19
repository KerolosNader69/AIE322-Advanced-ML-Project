# PROJECT_WALKTHROUGH — شرح مشروع Fuel Navigator للمراجعة

> الملف ده اتكتب بعد قراية كل ملفات المشروع (read-only). مفيش تدريب ولا evaluation اتشغّل؛ كل الأرقام اللي تحت مقتبسة من الكود والـ results الموجودة. أرقام الأسطر (مثلاً `env.py:56`) بتشير للنسخة الحالية من الملفات.
>
> **ملفات من اللستة اللي طلبتها وكانت ناقصة:** مفيش. كل الملفات موجودة (بما فيهم `docs/ENV_API.md` و`docs/SETUP.md` و`docs/figures/*.md`).
> **ملفات مش في اللستة وقريتها كمان:** `requirements.txt`, `requirements-docs.txt`, `.gitignore`, `docs/Project status report Fuel-Limited Navigator.pdf`, `agents/tuned_config.json`, `agents/qlearning_summary.json`, `agents/reinforce_summary.json`, `agents/dp_summary.json`, `results/training_time.json`.
> **ملفات اتعملت أوتوماتيك ومقريتهاش:** `build/`, `dist/`, `ursina_app.spec`, `__pycache__/`. ملفات الـ PNG والصوت (`assets/`, `docs/figures/*.png`) اتعدّدت بس من غير ما تتفتح.

---

## 1) المشروع في فقرة

المشروع ده اسمه **Fuel Navigator** (في الـ README اسمه **FuelQuest**، وفي الـ PDF **Fuel-Limited Navigator**). هو gridworld عشوائي (stochastic) حجمه **8 × 8**. الـ agent بيبدأ من `START = (0, 0)` وهدفه يوصل لـ `GOAL = (7, 7)`. كل خطوة بتكلّف **1 fuel**، والـ fuel بيبدأ من **15** (`MAX_FUEL`)، ولو وصل **0** قبل الـ goal الـ episode بيخلص بـ **-50**. فيه **6 walls** و**4 hazards** (دخولها = **-50** وبينهي الـ episode) و**3 collectibles** (**+5** مرة واحدة بس) و**2 recharge stations** بترجّع الـ fuel لـ 15. الحركة مش مضمونة: **0.9** تنفّذ الاتجاه المقصود، و**0.1** بيعمل slip لاتجاه عشوائي من الـ 4 (يعني الاتجاه المقصود احتماله الفعلي 0.925). الـ rewards: خطوة عادية **-1**، الوصول للـ goal **+100**. الـ episode له حد أقصى **100 خطوة**، والـ discount `GAMMA = 0.95`. المشروع بيقارن تلات طرق على نفس الـ environment: **Value Iteration** (DP بيستخدم الـ model)، **Q-learning** (off-policy, model-free)، و**REINFORCE** (policy gradient)، مع **random baseline**. فوق كده فيه تلات واجهات عرض: Pygame 2D (`viz.py`)، صفحة three.js (`fuel_navigator_3d.html`)، ولعبة Ursina 3D (`ursina_app.py`) فيها عربيات وأصوات وبتتحوّل لـ exe.

---

## 2) File map

> ملحوظة: "Depends on" = الملف بيستورد/بيقرأ إيه. "Used by" = مين بيستخدمه.

### الكود الأساسي

| File | Purpose | Main functions / classes | Depends on | Used by |
|---|---|---|---|---|
| `env.py` (226 سطر) | قلب المشروع: الـ environment وكل القواعد في دالة واحدة `_transition` بتستخدمها `step()` وبناء `P` عشان DP والـ simulator ميتعارضوش. الـ state فيه 4 عناصر (row, col, fuel, mask) متشفّرة في int واحد. | `FuelNavigatorEnv` (`reset`, `step`, `encode`, `decode`, `_transition`, `_build_P`, `set_state`)، الثوابت `GAMMA`, `GRID_SIZE`, `WALLS`, `HAZARDS`, `COLLECTIBLES`, `RECHARGE`, `R_*` | `numpy` | كل الـ agents، `evaluate.py`، `viz.py`، `ursina_app.py`، `scripts/*`، `tests/*`، `run_random.py` |
| `agents/dp.py` (137) | Value Iteration بـ NumPy بس، بيقرأ `env.P` ويعمل vectorised sweeps. بعد ما يخلص بيطلّع greedy policy. | `DPAgent` (`_flatten_P`, `_q`, `train`, `act`, `evaluate`)، `main()` بتكتب `dp_summary.json` و`convergence_dp.csv` | `env.py` | `evaluate.py`, `viz.py`, `ursina_app.py`, `tests/test_dp.py`, `check_ursina_logic.py` |
| `agents/qlearning.py` (155) | Q-learning جدولي (tabular) بـ epsilon-greedy، epsilon بينزل geometric من 1.0 لـ 0.05 على 4000 episode. | `QLearningAgent` (`epsilon`, `act`, `_explore`, `train`, `evaluate`)، `main()` بتكتب logs وsummary | `env.py` | `evaluate.py`, `viz.py`, `ursina_app.py`, `scripts/tune_rl.py` |
| `agents/reinforce.py` (164) | REINFORCE بـ softmax policy على جدول logits `theta[s, a]` ومعاه baseline متحرك (moving average). | `ReinforceAgent` (`probs`, `act`, `_sample`, `train`, `evaluate`)، `main()` | `env.py` | `evaluate.py`, `viz.py`, `ursina_app.py`, `scripts/tune_rl.py` |
| `evaluate.py` (127) | الـ evaluation المشترك: بيدرّب كل agent على seeds 0–4 ويقيّمه greedy على 100 episode لكل seed على seeds 1000–1099، ويحسب mean و std. بيضيف Q-learning بـ 20,000 episode كـ sensitivity check، وrandom baseline. | `evaluate_random`, `summarise`, `main` | `env.py`, الـ 3 agents | بيكتب `results/*` اللي بتقراها `scripts/make_comparison.py` وREADME |
| `run_random.py` (23) | سكربت صغير: 100 episode بـ random agent وبيطبع average reward وsuccess rate. | (سكربت مباشر من غير دوال) | `env.py` | مذكور في `docs/SETUP.md:8` |

### الـ visualization

| File | Purpose | Main functions / classes | Depends on | Used by |
|---|---|---|---|---|
| `viz.py` (422) | واجهة Pygame 2D: menu وlevel بسبرايتات مرسومة بالكود، fuel gauge، path trail، chaser شكلي. بيحسب الـ episode كله الأول وبعدين يعرضه تدريجي (replay). | `build_policy`, `run_episode`, `draw_board`, `draw_game`, `run_menu`, `run_game`, `main` | `env.py`, الـ 3 agents, `pygame` | تشغيل يدوي (`python viz.py`) |
| `ursina_app.py` (884) | اللعبة النهائية 3D بـ Ursina: menu + صفحة Characters، board 3D، عربيات (زرقاء للاعب وحمرا للـ enemy)، live episode (كل خطوة `env.step` حقيقي)، HUD وbanner، صوت عند تغيير الشخصية. | `CHARACTERS` (جدول الشخصيات/الأعداء/الأصوات)، `get_policy`, `Board`, `Car`, `Game` (`_do_step`, `update`, `_cycle_player`, `_play_player_sound`), `main` | `env.py`, الـ 3 agents, `ursina`, `assets/` | `check_pairing.py`, `build_exe.md` (PyInstaller) |
| `fuel_navigator_3d.html` (272) | معاينة 3D بـ three.js (من CDN): replay لمسار DP مسجّل ومكتوب جوه الكود لـ seed 1000 (14 خطوة). | `advanceStep`, `startRun`, `animate` | `three.js` r128 من cdnjs/jsdelivr | فتح يدوي في المتصفح |
| `check_ursina_logic.py` (44) | فحص headless لمنطق اللعبة من غير نافذة: DP على seed 1000 لازم يطلّع goal / 14 خطوة / reward 92. | `live_episode`, `main` | `env.py`, `agents/dp.py` | تشغيل يدوي |
| `check_pairing.py` (29) | بيطبع كل لاعب مع الـ enemy بتاعه من جدول `CHARACTERS` ويتأكد إن الملفات موجودة والـ enemies مش ظاهرين كلاعبين. | (سكربت مباشر) | `ursina_app.py` (فيستورد `ursina`) | تشغيل يدوي |

### scripts/

| File | Purpose | Main functions / classes | Depends on | Used by |
|---|---|---|---|---|
| `scripts/check_design.py` (262) | design check: هل الـ recharge stations بتغيّر الـ optimal policy؟ فيه Value Iteration تاني مكتوب لوحده + simulation + ASCII map. | `value_iteration`, `evaluate`, `simulate`, `recharge_detail`, `ascii_map`, `main` | `env.py` | `make_figures.py`, `make_policy_figure.py` |
| `scripts/make_figures.py` (311) | بيعيد توليد كل الأشكال: grid_map, state_transition (+caption), step_flowchart.md, pseudocode.md، وبينادي policy map وcomparison. | `make_grid_map`, `make_state_transition`, `make_flowchart`, `make_pseudocode`, `main` | `env.py`, `check_design`, `make_policy_figure`, `make_comparison`, `matplotlib` | تشغيل يدوي → `docs/figures/` |
| `scripts/make_policy_figure.py` (164) | رسمة الـ optimal policy (`policy_map.png`) وبترفض ترسم لو الأرقام (41 sweeps, 34.806, 92.6%) اختلفت (assert). | `make_policy_map` | `check_design`, `env.py`, `matplotlib` | `make_figures.py` |
| `scripts/make_comparison.py` (113) | شكل المقارنة (`comparison.png`): success rate وaverage reward لكل method بـ error bars، وبيتحقق إن الأرقام المرسومة = `results/results_table.md` وإلا يوقف. | `draw_panel`, `check_against_table`, `make_comparison` | `results/results.json`, `results/results_table.md`, `matplotlib` | `make_figures.py` |
| `scripts/make_convergence.py` (51) | منحنى الـ training reward (moving average 100) من `agents/logs/*.csv`. | `load`, `main` | `agents/logs/*.csv`, `matplotlib` | تشغيل يدوي → `convergence.png` |
| `scripts/tune_rl.py` (66) | hyperparameter search على validation seeds 500–599 لـ Q-learning وREINFORCE. | `score`, `search`, `main` | `env.py`, `qlearning.py`, `reinforce.py` | بيكتب `agents/tuned_config.json` |
| `scripts/teammate_smoke_test.py` (67) | فحص سريع: 3 episodes عشوائية والتأكد إن كل state بيتفك صح وإن `P` بيغطي كل transition حصل في الـ simulator. | `main` | `env.py` | `docs/ENV_API.md:116` |
| `agents/__init__.py`, `scripts/__init__.py` | ملفات فاضية (0 سطر) عشان `python -m agents.dp` و`python -m scripts.tune_rl` يشتغلوا. | — | — | — |

### tests/

| File | Purpose | Main tests | Depends on | Used by |
|---|---|---|---|---|
| `tests/test_env.py` (147) | 14 test على الـ environment، بيستخدم `NoSlip` stub عشان `step()` يبقى deterministic. | `test_layout_is_valid`, `test_probabilities_sum_to_one`, `test_encode_decode_roundtrip`, `test_wall_keeps_agent_in_place`, `test_goal_ends_episode_with_100`, `test_hazard_…`, `test_out_of_fuel_…`, `test_recharge_…`, `test_collectible_pays_once`, `test_truncation_flag`, `test_P_matches_simulator_support`, `test_seeded_runs_reproducible` | `env.py`, `pytest` | `pytest` |
| `tests/test_dp.py` (87) | 4 tests على DP: Bellman optimality، الـ policy مبتخبطش في حيطة بلا فايدة، الأرقام المرجعية، وتشخيصات التدريب. | `test_value_satisfies_bellman_optimality`, `test_policy_never_bumps_a_wall`, `test_reproduces_reference_numbers`, `test_training_records_diagnostics` | `env.py`, `agents/dp.py` | `pytest` |

### docs وملفات التوثيق

| File | Purpose | Depends on | Used by |
|---|---|---|---|
| `README.md` | وصف المشروع والـ environment وطريقة التشغيل وجدول النتايج. | — | الواجهة الأولى للريبو |
| `CONTRIBUTIONS.md` | مين عمل إيه (3 أعضاء) والدليل (ملفات + commit hashes). | git history | المراجعة |
| `build_exe.md` | خطوات بناء الـ exe بـ PyInstaller، الأمر اللي اشتغل فعلاً، وسجل التحقق. | `ursina_app.py` | البناء |
| `docs/ENV_API.md` | دليل الـ environment للزمايل: الـ state والـ actions و`P` والـ rewards والثوابت والأرقام المرجعية (v1.0). | `env.py` | الفريق |
| `docs/SETUP.md` | قواعد الـ environment باختصار، الانحرافين المتعمدين عن الـ spec (الـ mask، وحد الـ 100 خطوة برا `P`)، وطريقة تعديل الـ level. | `env.py` | الفريق |
| `docs/figures/pseudocode.md` | pseudocode للـ `_transition` و`step` و`build_P` (متولّد من ثوابت `env.py`). | `scripts/make_figures.py` | التقرير |
| `docs/figures/step_flowchart.md` | flowchart بـ mermaid لدالة `step`. | `scripts/make_figures.py` | التقرير |
| `docs/figures/state_transition_caption.txt` | caption لشكل `state_transition.png` (10 states, 14 edges). | `scripts/make_figures.py` | التقرير |
| `docs/figures/*.png` (اتعدّت بس) | `comparison.png`, `convergence.png`, `grid_map.png`, `policy_map.png`, `state_transition.png`. | scripts المناسبة | التقرير/README |
| `docs/Project status report Fuel-Limited Navigator.pdf` | تقرير حالة من صفحتين: اللي اتعمل لكل عضو + جدول النتايج. | — | التقرير |
| `assets/characters/README.txt` | تعليمات: PNG بخلفية شفافة مربّع حوالي 256×256؛ الشخصيات الـ 6 اتعدّت بس (`DanAdam`, `EyadElmogi`, `KenzyMadbouly`, `MoamenEldeeb`, `MortadaMansour`, `abdelati`). | — | `ursina_app.py` |
| `assets/sounds/` (اتعدّت بس) | `AbdelAty`, `DanAdam`, `EyadElmogy` كل واحد بنسختين `.m4a` و`.ogg`. | — | `ursina_app.py` (الـ `.ogg`) |
| `requirements.txt` / `requirements-docs.txt` / `.gitignore` | `numpy`, `pytest` / `-r requirements.txt` + `matplotlib` / قايمة ignore. | — | — |

### results/ وملفات الـ agents (بيانات)

| File | محتواه | بيتكتب بواسطة | بيتقرا بواسطة |
|---|---|---|---|
| `results/results.json` | metrics لكل method لكل seed (`per_seed`) + `summary` (mean/std) + `training_time_s`. | `evaluate.py` | `make_comparison.py` |
| `results/results_table.md` | جدول النتايج النهائي (5 صفوف). | `evaluate.py` | `make_comparison.py` (للتحقق)، README |
| `results/training_time.json` | أزمنة التدريب لكل seed. | `evaluate.py` | — |
| `agents/dp_summary.json`, `agents/convergence_dp.csv` | ملخص DP على seeds 0..999 و41 sweep (42 سطر مع الـ header). | `agents/dp.py` | — |
| `agents/qlearning_summary.json`, `agents/reinforce_summary.json` | ملخص كل seed لكل agent (success, reward, train time). | `qlearning.py`, `reinforce.py` | — |
| `agents/tuned_config.json` | نتايج الـ grid search (QL: 10 تركيبة، RF: 15 تركيبة) على seeds 500–599. | `scripts/tune_rl.py` | **مفيش كود بيقراه** (شوف قسم 6) |
| `agents/logs/qlearning_seed0..4.csv`, `agents/logs/reinforce_seed0..4.csv` | reward لكل training episode (5000 سطر + header لكل ملف). | `qlearning.py`, `reinforce.py` | `make_convergence.py` |

---

## 3) إزاي القطع بتتوصّل ببعض

```
                         env.py
          (rules in _transition -> step() and P)
        /                |                    \
       v                 v                     v
agents/dp.py     agents/qlearning.py    agents/reinforce.py
(Value Iteration (sampling via step(),  (sampling via step(),
 on env.P)        epsilon-greedy)        softmax + baseline)
       \                 |                     /
        \                |  scripts/tune_rl.py (val seeds 500-599)
         \               |        -> agents/tuned_config.json (not read by code)
          v              v                   v
        evaluate.py   (train seeds 0-4, eval seeds 1000-1099)
                |  writes
                v
   results/results.json, results_table.md, training_time.json
                |                                   agents/logs/*.csv
                v                                          |
   scripts/make_comparison.py (checks the table)           v
   scripts/make_figures.py -> grid_map, state_transition,  scripts/make_convergence.py
                              flowchart, pseudocode,       -> convergence.png
                              policy_map (check_design)
                |_______________ docs/figures/ ______________|

env.py + 3 agents -----> viz.py (pygame, computes episode then replays it)
env.py + 3 agents -----> ursina_app.py (3D, LIVE env.step per move, cars, sounds)
                              |--> check_ursina_logic.py (headless), check_pairing.py
                              '--> PyInstaller (build_exe.md) -> dist/ursina_app.exe
env.py layout (copied by hand) -> fuel_navigator_3d.html (recorded DP path replay)

tests/ (pytest, 18 tests) --> env.py, agents/dp.py
```

---

## 4) الأرقام الأساسية ومصدر كل رقم

| الرقم | القيمة | المصدر |
|---|---|---|
| Grid | `GRID_SIZE = 8` (8 × 8) | `env.py:25` |
| عدد الـ states | `8 * 8 * 16 * 8 = 8192` (row × col × fuel 0..15 × mask 0..7) | `env.py:56`, `docs/ENV_API.md:33` |
| Actions | 4: `0=up, 1=down, 2=left, 3=right` | `env.py:46-47` |
| Slip probability | `SLIP_PROB = 0.1` (الاتجاه المقصود فعلياً 0.925، كل اتجاه تاني 0.025) | `env.py:28`, `docs/ENV_API.md:50` |
| Discount | `GAMMA = 0.95` | `env.py:23` |
| Fuel | `MAX_FUEL = 15` (البداية وقيمة الـ recharge) | `env.py:26` |
| حد الـ episode | `MAX_STEPS = 100` | `env.py:27` |
| Layout | start (0,0)، goal (7,7)، 6 walls، 4 hazards، 3 collectibles، 2 recharge | `env.py:31-36` |
| Rewards | `R_STEP = -1`، `R_COLLECT = 5`، `R_GOAL = 100`، `R_HAZARD = -50`، `R_NO_FUEL = -50` | `env.py:39-43` |
| أولوية الأحداث | hazard > goal > recharge > out-of-fuel | `env.py:112-113` |
| DP | `theta = 1e-6`, `max_sweeps = 10000`؛ النتيجة: 41 sweeps، `V(start) = 34.806` | `agents/dp.py:33`, `dp.py:127-128`, `tests/test_dp.py:76-77` |
| DP على seeds 0..999 | success 92.6%، avg reward 79.62 | `dp.py:129-130`, `tests/test_dp.py:79-80`, `agents/dp_summary.json` |
| Q-learning | `ALPHA = 0.1`، epsilon `1.0 → 0.05`، `N_EPISODES = 5000`، `DECAY_EPISODES = 4000`، `q_init = 0.0`، gamma 0.95 | `agents/qlearning.py:34-37`, `:44` |
| Q-learning sensitivity | `n_episodes=20000, decay_episodes=16000` (مش الـ spec، sensitivity check) | `evaluate.py:84-88` |
| REINFORCE | `LR = 0.02` (الـ spec الأصلي 0.01)، `BASELINE_BETA = 0.9`، `N_EPISODES = 5000`، `theta` بتبدأ أصفار | `agents/reinforce.py:35-37`, `:48` |
| Training seeds | `(0, 1, 2, 3, 4)` | `evaluate.py:31` |
| Validation seeds (tuning) | `range(500, 600)` | `scripts/tune_rl.py:24` |
| Evaluation seeds | `range(1000, 1100)` = 100 episode لكل training seed | `evaluate.py:32`, `results.json` (`"eval_seeds": "1000..1099"`, `"episodes_per_seed": 100`) |
| Random baseline | 5 blocks × 20 episode من نفس seeds التقييم | `evaluate.py:96-98` |
| Chaser (شكلي) | بيتأخر `CHASE_LAG = 3` خطوات | `viz.py:35`, `ursina_app.py:53` |
| سرعة اللعبة | Slow/Normal/Fast = 2 / 4 / 8 steps per second | `ursina_app.py:55` |
| الصوت | `VOLUME = 0.6` (و`Audio.volume_multiplier` الافتراضي في Ursina = 0.5، يعني الفعلي حوالي 0.3) | `ursina_app.py:52`, `:563` |
| عدد الـ tests | 18 (14 في `test_env.py` + 4 في `test_dp.py`) | `CONTRIBUTIONS.md:13` |

**جدول النتايج الرئيسي** (greedy، 100 episode × 5 seeds، mean ± std عبر الـ training seeds) — من `results/results_table.md`:

| Method | Average reward | Success rate | Fuel-out rate | Training time (s) |
|---|---:|---:|---:|---:|
| Value Iteration | 77.39 ± 0.00 | 91.0% ± 0.0 | 0.0% | 0.04 |
| Q-learning | -0.24 ± 34.89 | 40.0% ± 20.1 | 43.8% | 0.25 |
| REINFORCE | 48.21 ± 14.34 | 78.8% ± 8.5 | 7.6% | 1.49 |
| Q-learning (20,000 episodes) | 54.62 ± 7.99 | 75.6% ± 5.7 | 11.2% | 1.11 |
| Random baseline | -62.18 ± 0.35 | 0.0% ± 0.0 | 64.0% | N/A |

الـ success rate لكل seed (من `results.json`): Q-learning `[0.51, 0.0, 0.47, 0.54, 0.48]`، REINFORCE `[0.79, 0.66, 0.84, 0.74, 0.91]`، Q-learning 20,000 `[0.81, 0.83, 0.71, 0.75, 0.68]`. يعني seed 1 في Q-learning مااتعلّمش خالص (0%)، وده اللي مكبّر الـ std لـ 20.1.

---

## 5) أسئلة المراجع المتوقعة

**س1: ليه الـ state فيه الـ collectible mask وهو مش في الـ spec (row, col, fuel)؟**
عشان الـ collectible بيدفع **مرة واحدة بس**. من غير الـ mask، `P` (اللي هي دالة في الـ state بس) مش هتقدر تعبّر إن الخلية بقت فاضية، وDP هيتعلّم يلف على الـ +5 للأبد (farming). بالـ mask بقى عندنا 3 bits (واحد لكل collectible) فالـ states بقت **8192** بدل 1024، وبقت العملية Markov. الإجابة في `env.py:9-15`، `docs/SETUP.md` ("Two deliberate deviations")، و`docs/ENV_API.md:31`. اختبار الـ "pays once" في `tests/test_env.py` (`test_collectible_pays_once`).

**س2: ليه DP "exact" وإيه حدوده؟**
DP هنا Value Iteration على `env.P` الحقيقي (نفس `_transition` اللي بيستخدمه الـ simulator)، فالـ Bellman optimality update (`agents/dp.py:72`: `V_new = self._q(V).max(axis=1)`) بيتحل على الـ model الكامل لحد ما أكبر تغيير < `theta = 1e-6` (41 sweeps). اختبار `test_value_satisfies_bellman_optimality` بيتأكد بلوب عادية على `P`. **الحدود:** (1) محتاج الـ model معروف بالكامل (في الـ RL الحقيقي مش دايماً متاح)؛ (2) الجدول بيكبر مع عدد الـ states (8192 × 4 actions هنا صغير، بس مش scalable)؛ (3) حد الـ 100 خطوة **مش داخل `P`** (`env.py:149-150`) فالـ policy مش بتعتمد على الوقت المتبقي، وده هو سبب إن أحياناً الـ DP مش 100% (91.0% success: 9% hazard)؛ (4) الـ `V(start) = 34.806` هو قيمة **discounted** (gamma 0.95) فمينفعش تقارنه بـ average reward = 77.39 (مجموع undiscounted).

**س3: ليه REINFORCE بيستخدم baseline؟**
الـ Monte Carlo return `G_t` عالي الـ variance (rewards من -50 لـ +100). طرح baseline `b` من `G_t` بيقلّل الـ variance من غير ما يغيّر الـ expected gradient (مفيش bias لأن `b` مش بتعتمد على الـ action). الكود: `theta[s_t, :] += lr * (G_t - b) * (onehot(a_t) - pi)` في `agents/reinforce.py:93-97`، والـ baseline بيتحدّث بعد كل episode بـ moving average `b <- beta*b + (1-beta)*G_0` (`reinforce.py:99`, `beta = 0.9`). ملحوظة للمراجع: الـ baseline هنا **رقم واحد عام**، مش state-dependent value function، فتقليل الـ variance محدود (الـ std بين الـ seeds لسه 8.5% في success).

**س4: ليه Q-learning بيعتبر off-policy؟**
عشان الـ behavior policy (اللي بيجمّع الخبرة) هي **epsilon-greedy** (`agents/qlearning.py:69-72`)، بينما الـ target policy (اللي بيتعلّمها) هي الـ greedy: الـ target بيستخدم `max` على الـ actions في الـ state الجاي: `target = r + self.gamma * self.Q[s2].max()` (`qlearning.py:88`). يعني بيتعلّم قيمة الـ greedy policy حتى وهو بيستكشف. الـ terminal outcomes (goal, hazard, no_fuel) مبتعملش bootstrap (`:85-86`). التقييم في الآخر greedy (`act`).

**س5: إزاي الـ evaluation بيتجنّب الـ tuning على الـ test seeds؟**
فيه تلات مجموعات seeds منفصلة: **training** (0–4) في `evaluate.py:31`، **validation** (500–599) للـ tuning في `scripts/tune_rl.py:24`، و**evaluation** (1000–1099) في `evaluate.py:32`. الـ tuning بيتسجّل على الـ validation بس (`tune_rl.py:3-6`)، والـ LR اتغيّر من 0.01 لـ 0.02 على أساس validation success (0.656 → 0.75 في `agents/tuned_config.json`). نفس seeds التقييم بتتستخدم لكل الـ methods (مقارنة عادلة). **تحفّظات:** الرقم المرجعي لـ DP (92.6%) محسوب على seeds 0..999 (مش على 1000..1099)، والـ agents بيكتبوا `"dp_benchmark_success_rate": 0.926` جنب نتايجهم المقيّمة على 1000..1099 (شوف قسم 6).

**س6: اللعبة 3D والصوت بيأثروا على النتايج ولا لأ؟**
**لأ.** اللعبة بتستورد `env.py` والـ agents من غير ما تعدّل فيهم. كل خطوة هي `env.step(agent.act(state))` حقيقي (`ursina_app.py:687-695`)، والـ HUD والـ banner بياخدوا reward و`info["outcome"]` من `env.step()` مباشرة (`:691`, `:708`) من غير ما الـ UI يحسب قواعد. الـ chaser **شكلي بس** (بيعيد مسار الـ agent متأخر 3 خطوات، `:794-805`) ومبيلمسش الـ env. اختيار الشخصية (الصورة والعربية والصوت) مبيغيّرش الـ policy ولا الـ reward. الصوت بيشتغل بس لما تغيّر الشخصية في صفحة Characters (`:541-566`) ويتوقف لما تخرج منها (`:625`, `:635`). **اللي ليه علاقة بالأرقام:** اللعبة بتدرّب Q-learning وREINFORCE بـ **training seed 0 بس** (`ursina_app.py:91-97`) وده مختلف عن متوسط الـ 5 seeds اللي في الجدول (Q-learning seed 0 = 51% success مقابل متوسط 40.0%). DP على seed 1000 بيطلّع goal / 14 خطوة / reward 92 (`check_ursina_logic.py:35-37`).

**س7: إيه اللي لسه ماتعملش؟**
- مفيش تقرير كامل في الريبو؛ `CONTRIBUTIONS.md` بيذكر "report sections 1 to 4" و"5 to 7" لكن اللي موجود في `docs/` تقرير حالة (PDF) بس.
- Q-learning على 5,000 episode **مش converged** (README.md:122: "has not converged")؛ الـ 20,000 episode هي sensitivity check مش الـ spec.
- مفيش tests لـ `qlearning.py` ولا `reinforce.py` ولا `evaluate.py` ولا `viz.py` ولا `ursina_app.py` (الـ 18 test كلهم على `env.py` و`dp.py`).
- الـ README مش متحدّث (مفيش ذكر لـ Ursina ولا الـ exe، ولسه فيه ملحوظات template — شوف قسم 6).
- مفيش license (`README.md:144`).
- `CONTRIBUTIONS.md:58` فيه سطر "To verify before submission" عن مؤلفي الـ commits، ولسه مفيش ذكر لمين عمل الـ 3D app والأصوات والـ exe.
- ملف الـ `.gitignore` فيه أسطر ملهاش تأثير (شوف قسم 6).
- Q-learning وREINFORCE وكل الأرقام متاخدة من تشغيل واحد لـ `evaluate.py`؛ الأزمنة بتتغيّر مع كل تشغيل (الـ PDF نفسه بيقول كده).

---

## 6) نقاط ضعف معروفة (تناقضات / غير موثّق / ممكن تتسأل عليه)

> كل نقطة معاها الملف والسطر والاقتباس. حيث ملفين مختلفين، ذكرتهم الاتنين ومااخترتش واحد.

1. **README بيوصف الـ state من غير الـ mask.**
   `README.md:17`: "The agent's state includes its row, column, and remaining fuel." بينما `env.py:15`: "So a full state is (row, col, fuel, collected_mask)" و`docs/ENV_API.md:33`: "`n_states = 8 * 8 * 16 * 8 = 8192`". كمان `README.md:20`: "Starts at up to 15 units" (الكود: بيبدأ دايماً 15، `env.py:180`).

2. **رقمين مختلفين لـ DP، ومقارنة بـ benchmark من seeds تانية.**
   `agents/dp.py:129` / `tests/test_dp.py:79`: success **92.6%** (seeds 0..999، `dp_summary.json`: `"eval_seeds": "0..999"`)، بينما `results/results_table.md:3`: **91.0% ± 0.0** على 1000..1099. `agents/qlearning.py:146` و`agents/reinforce.py:155` بيكتبوا `"dp_benchmark_success_rate": 0.926` جنب نتايج متقيّمة على `"eval_seeds": "1000..1099"`. الـ README بيشرح ده في `README.md:121` والـ PDF كمان، لكن الـ JSON summaries مفيهاش الشرح.

3. **أزمنة التدريب مختلفة في تلات أماكن.**
   `README.md:114-117`: 0.03 / 0.25 / 1.55 / 1.23. `results/results_table.md:3-6`: 0.04 / 0.25 / 1.49 / 1.11. الـ PDF صفحة 2: 0.04 / 0.24 / 1.47 / 1.09. جدول `results_table.md` متسق مع `results/training_time.json` (حسبت المتوسطات: 1.49 و1.11 لـ REINFORCE وQ-learning 20,000)، يعني README والـ PDF أرقامهم قديمة من تشغيل تاني. كمان `agents/reinforce_summary.json`: `"train_time_mean_s": 1.5003` و`qlearning_summary.json`: `0.2959`.

4. **`evaluate.py` بيحيل على ملف مفيهوش البروتوكول.**
   `evaluate.py:3`: "Protocol (docs/SETUP.md): 5 training seeds (0-4)…". بدوّرت في `docs/SETUP.md` على seed/1000/held-out/evaluation ومفيش أي نتيجة. البروتوكول موجود فعلاً في docstring بتاع `evaluate.py` نفسه وفي `README.md:98-100`.

5. **`tune_rl.py` بيقول إن الـ final runs بتقرأ `tuned_config.json` — ومحدش بيقراه.**
   `scripts/tune_rl.py:5-6`: "…is written to agents/tuned_config.json, which the final runs read." لكن الـ hyperparameters متكتّبة ثابتة في `agents/qlearning.py:34-37` و`agents/reinforce.py:35-37`؛ بحثت بـ grep عن `tuned_config` في كل ملفات `.py` ومالقيتش غير سطر الكتابة (`tune_rl.py:59`). يعني القيم المضبوطة (QL: `decay_episodes 4000, q_init 0.0`؛ RF: `lr 0.02, beta 0.9`) اتنقلت يدوي. (متطابقة مع الـ defaults حالياً.) كمان الـ grid بتاع Q-learning مفيهوش `alpha` (`tune_rl.py:26`).

6. **الـ PDF بيقول إن `run_random.py` هو مصدر الـ random baseline — والكود بيقول غير كده.**
   PDF صفحة 1: "run_random.py supplies the random baseline". لكن `evaluate.py:36-51` فيه `evaluate_random` خاص بيه، و`evaluate.py:96-98` بيقسّم seeds التقييم لـ 5 blocks × 20. أما `run_random.py:6-9` فبيعمل 100 episode بـ env seed 0 و agent rng seed 1 (بروتوكول مختلف)، ورقمه مش مسجّل في `results/`.

7. **قيمة ثابتة مكتوبة يدوي في الـ convergence plot.**
   `scripts/make_convergence.py:38`: `ax.axhline(77.39, …, label="DP greedy policy, avg reward (eval)")` — الرقم 77.39 مش بيتقرأ من `results/results.json`، فلو الـ evaluation اتغيّر الشكل هيتجاهل التغيير.

8. **الـ std بتاع DP والـ random baseline معناه مختلف.**
   `evaluate.py:71`: DP بيتحسب مرة واحدة وبيتكرّر 5 مرات (`* len(TRAIN_SEEDS)`) فالـ std = 0.00 بالتعريف. والـ random baseline `evaluate.py:97` الـ "seeds" فيه عبارة عن 5 blocks × 20 episode (مش 100 episode لكل seed)، فالـ ± بتاعه مش قابل للمقارنة المباشرة مع باقي الصفوف (مذكور في README و`evaluate.py` بس بشكل مختصر).

9. **معالجة الـ truncation مختلفة بين Q-learning وREINFORCE.**
   `agents/qlearning.py:7-8`: "A step-limit truncation is not a real terminal state, so it does bootstrap." وكودها `:85-88` بيعمل bootstrap لو الـ outcome `timeout`. أما `agents/reinforce.py:87-90` بيحسب الـ return كأن الـ episode بيخلص عند آخر خطوة (من غير bootstrap). فرق صغير لأن الـ timeouts نادرة (`results.json`: REINFORCE timeout 0.002)، لكن ممكن حد يسأل عنه.

10. **اللعبة بتستخدم policy من seed 0 بس.**
    `ursina_app.py:91-97` (ونفس الفكرة في `viz.py:55-61`): `QLearningAgent(env, seed=0)` / `ReinforceAgent(env, seed=0)`. Q-learning seed 0 فيه success 51% بينما متوسط الجدول 40.0% (والـ seed 1 مااتعلّمش، 0%). فاللي بيشوفه المستخدم في اللعبة مش "متوسط" الـ method. ملحوظة: build_exe.md:77-78 بيقول "(5,000 episodes, one training seed)" فهو معترف بيها جزئياً.

11. **صفحة الـ HTML مش متزامنة مع اللعبة وبتحسب الـ reward يدوي.**
    `fuel_navigator_3d.html:42`: "Layout (same as env.py)" لكن ترتيب الـ collectibles في `:45` (`[[1,4],[2,6],[5,1]]`) غير ترتيب `env.py:35` (`((2, 6), (5, 1), (1, 4))`) (مش مؤثر لأنه بيستخدمه Set، لكن الادعاء "same" مش دقيق). الـ reward بيتحسب في الـ JavaScript نفسه: `:194` `reward += -1` و`:202` `reward += 101`، يعني مش من `env.step()` زي الـ Ursina app. المسار مسجّل ثابت (`:49`)، والشخصيات `CHARACTERS = ["Robot"]` (`:50`). وبيحمّل three.js من CDN (`:39-40`) فمحتاج إنترنت.

12. **ملفات الـ requirements ناقصة.**
    `requirements.txt`: `numpy` و`pytest` بس. `README.md:68`: `pip install numpy pygame` (pygame مش في `requirements.txt`، و`matplotlib` موجود في `requirements-docs.txt` بس). مفيش أي ملف بيحدد `ursina` و`pyinstaller` و`imageio-ffmpeg` (اللي اتستخدم لتحويل الصوت) غير الجملة في `build_exe.md:13`. و`README.md` ماذكرش `ursina_app.py` خالص.

13. **README فيه بقايا template وتسمية متضاربة.**
    `README.md:55`: "The structure above follows the project design. Update it if the repository uses different filenames or folders." و`:96`: "These are design settings and may change…" و`:100`: "The planned metrics are:". الاسم: `README.md:1` "FuelQuest"، `docs/SETUP.md:1` "Fuel Navigator"، الـ PDF "Fuel-Limited Navigator"، و`CONTRIBUTIONS.md:3` "FuelQuest (Fuel-Limited Navigator)". هيكل المشروع في `README.md:40-53` مش بيعرض `ursina_app.py` ولا `docs/` ولا `assets/`.

14. **`build_exe.md` فيه رقمين متناقضين لحجم الـ exe.**
    `build_exe.md:48`: "about 113 MB with the current `assets/characters/`" بينما `:66-67`: "They are 256 x 256 px, which keeps the exe small." الحجم الفعلي حالياً `dist/ursina_app.exe` = **72,814,363 bytes (69.4 MB)** (بعد تصغير الصور وإضافة الصوت). كمان الملف مبيذكرش `assets/sounds/` ولا تحويل الـ OGG.

15. **`.gitignore` فيه أسطر مكتوبة بـ UTF-16 فمش شغّالة.**
    الأسطر من 9 لـ 14 (`build/`, `dist/`, `*.spec`, `.venv_ursina/`, `.tmp_build/`, `__pycache__/`) متخزّنة بـ null bytes بين كل حرف (ظاهرة كـ `b u i l d /` في العرض؛ الـ bytes: `/ \0 \r \0 \n \0`). git مش هيفهمها كـ patterns، وده متسق مع إن `build/` و`dist/` ظهروا كـ untracked. كمان السطر الأول فيه BOM.

16. **`check_pairing.py:3` والـ build doc بيفترضوا مكان الـ venv.**
    `check_pairing.py:3`: "Run: .venv_ursina/Scripts/python.exe check_pairing.py". الـ venv اللي اتستخدم في الاختبار كان متعمل في الفولدر اللي فوق المشروع (`F:\AdvancedMachineProject\.venv_ursina`)، مش جوه `fuel_navigator/` (ده من تاريخ شغل الجلسة، مش من ملف).

17. **Value Iteration متكرّر مرتين.**
    `scripts/check_design.py:35-62` (`value_iteration`) فيه implementation تاني مستقل عن `agents/dp.py:66-81`. الاتنين بيدّوا 41 sweeps، لكن أي تعديل في واحد منهم لازم يتكرّر في التاني (`make_figures.py:26` و`make_policy_figure.py` بيستخدموا النسخة بتاعة `check_design`).

18. **تفاصيل صغيرة (cosmetic):**
    `agents/qlearning.py:116`: `runs, summaries = [], []` والـ `summaries` مش مستخدمة. `ursina_app.py:3-4` فيه سطر docstring مقطوع في النص، و`:42` `from pathlib import Path` في نص الملف، و`:864` بيستخدم `__import__("pathlib")`. `scripts/make_figures.py` docstring مابيذكرش `policy_map.png` ولا `comparison.png`.

19. **ملاحظة على `CONTRIBUTIONS.md`.**
    `CONTRIBUTIONS.md:58`: "To verify before submission: the author of each commit in the table above." يعني الـ hashes (`664977c`, `ec05960`, `4ffcf29`…) لسه محتاجة تتأكد (`git log --format="%h %an %s"`). ومفيش ذكر للـ 3D app ونظام الشخصيات والصوت والـ exe في أي جدول مساهمات (`README.md:136-140` كمان).

---

### ملخّص سريع للمراجعة (3 جمل)
1. الـ environment (`env.py`) هو المصدر الوحيد للقواعد، وDP وQ-learning وREINFORCE والـ evaluation واللعبة كلهم بيعتمدوا عليه من غير ما يكرّروا القواعد.
2. النتايج الرسمية في `results/results_table.md` (Value Iteration 91.0% success، REINFORCE 78.8%، Q-learning 40.0% عند 5,000 episode و75.6% عند 20,000)، والـ evaluation على seeds 1000–1099 منفصل عن الـ tuning (500–599) والتدريب (0–4).
3. أهم نقط الضعف اللي تتجهّز ليها: تضارب أرقام DP (92.6% مقابل 91.0%)، وأزمنة التدريب في README/PDF، وقيمة `tuned_config.json` اللي مش بتتقرا، وملف `.gitignore` المكسور، وغياب tests للـ RL agents.
