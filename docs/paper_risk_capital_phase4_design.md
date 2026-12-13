# المرحلة الرابعة: مراقبة المخاطر وإدارة رأس المال الورقي

## 1. الهدف والحدود

تضيف هذه المرحلة طبقة حتمية فوق `Paper Execution Engine` لتحديد ما إذا كان يمكن قبول صفقة ورقية، وما هو حجمها الافتراضي، وكيف يتغير رأس المال الافتراضي والتعرض والسحب بعد كل تسوية.

هذه ليست إدارة أموال حقيقية ولا توصية بحجم استثمار فعلي. رأس المال هنا **دفتر محاكاة مستقل** يستخدم لاختبار الانضباط والحدود وتعارض الإشارات. لا توجد أوامر حية، ولا اتصال بوسيط، ولا يملك أي مكوّن في هذه المرحلة صلاحية تغيير `CIO_GATE`.

لا تستخدم الطبقة ثقة الوكيل الذاتية كاحتمال معاير ولا تحولها تلقائيًا إلى حجم مركز. أي استخدام مستقبلي لها يحتاج عقد معايرة منفصل واختبارات خارج العينة.

## 2. المبادئ الرقابية

1. **Fail closed:** نقص السعر أو الوقف أو رأس المال أو إعدادات المخاطر ينتج `BLOCKED` ولا ينتج حجمًا تقديريًا.
2. **الفصل بين القرار والتنفيذ:** قرار المخاطر يحدد الأهلية والحجم الافتراضي؛ المحرك الورقي وحده يحسب الدخول والخروج والتسوية.
3. **رأس مال افتراضي فقط:** كل الأرصدة والحدود تحمل `paper_only=true` و`live_execution_allowed=false`.
4. **عدم تجاوز CIO:** نتيجة `RISK_CAPITAL_GATE` استشارية/بحثية ولا تعدل القرار الرسمي الحتمي.
5. **حدود صريحة قبل الحساب:** لا يسمح بتجاوز الحد ثم تسجيله بعد التنفيذ.
6. **لا double counting:** الالتزام المحجوز للمراكز المفتوحة يدخل في حساب التعرض المتاح.
7. **لقطات قابلة لإعادة الإنتاج:** كل قرار مرتبط بـ `run_id`, `capital_snapshot_id`, `risk_config_hash`, `policy_version`.
8. **تجميد عند الخطر:** خرق حد السحب أو خسارة الجلسة قد يضع الحساب الورقي في `HALTED` حتى وجود حدث فتح واضح، ولا تعاد الحالة تلقائيًا.

## 3. دورة القرار

```text
PaperSettlement / Open Positions
              │
              ▼
Capital Snapshot ──► Risk Inputs Validation
              │                 │
              │                 └── missing/invalid ──► BLOCKED
              ▼
Exposure & Loss Limits
              │
              ├── limit breach ──► REJECTED / HALTED
              │
              ▼
Deterministic Position Sizing
              │
              ▼
Risk Capital Decision
              │
              ├── APPROVED_FOR_PAPER
              └── BLOCKED / REJECTED
              │
              ▼
Paper Execution Engine
              │
              ▼
Updated Capital Snapshot + Risk Events
```

لا ينشئ `Risk Capital Decision` أمرًا. هو عقد قبول وحجم افتراضي يستهلكه محرك المرحلة الثالثة.

## 4. نموذج رأس المال الافتراضي

### `PaperCapitalConfig`

إعداد ثابت لكل تجربة:

- `capital_config_id`
- `initial_capital`
- `base_currency`
- `risk_per_trade_pct`
- `max_gross_exposure_pct`
- `max_net_exposure_pct`
- `max_concurrent_positions`
- `max_symbol_concentration_pct`
- `max_daily_loss_pct`
- `max_drawdown_pct`
- `sizing_method`
- `fee_rate`
- `slippage_rate`
- `paper_only`
- `live_execution_allowed`

القيم الافتراضية لا تُنشأ بصمت داخل المحرك؛ يجب أن توجد في ملف إعدادات ذي نسخة وبصمة.

### `PaperCapitalSnapshot`

لقطة بعد كل حدث مهم:

- `snapshot_id`
- `run_id`
- `as_of_utc`
- `equity`
- `cash`
- `reserved_margin`
- `realized_pnl`
- `unrealized_pnl`
- `gross_exposure`
- `net_exposure`
- `drawdown_pct`
- `daily_pnl_pct`
- `open_positions`
- `risk_state`
- `source_event_hash`

في النموذج المحافظ، لا تُحسب قيمة mark-to-market من سعر مستقبلي غير متاح عند لحظة القرار. عند غياب السعر الحالي تُحفظ `unrealized_pnl` كـ `null` وتُحجب المقاييس التي تحتاجها.

## 5. نموذج المخاطر

### مصادر الخطر

يُحسب الخطر لكل صفقة من المسافة إلى الوقف والتكلفة المعلنة، لا من `agent_confidence`:

```text
risk_per_unit = abs(entry_price - stop_loss) * contract_value + estimated_cost_per_unit
risk_budget = equity * risk_per_trade_pct
quantity = floor(risk_budget / risk_per_unit, quantity_step)
```

يجب تعريف `contract_value` و`quantity_step` صراحة. إذا كان الأصل XAU/USD ممثلًا بالأونصة، تسجل الوحدة `ounce`; ولا يجوز خلط الأونصة باللوت دون تحويل معلن.

### حدود القبول

يرفض القرار إذا تحقق أحد الشروط التالية:

- `quantity <= 0`.
- الوقف مفقود أو في جهة خاطئة بالنسبة للاتجاه.
- الخطر بعد التكاليف يتجاوز `risk_per_trade_pct`.
- التعرض الإجمالي بعد الإضافة يتجاوز الحد.
- التعرض الصافي بعد الإضافة يتجاوز الحد.
- عدد المراكز يتجاوز الحد.
- تركيز XAU/USD يتجاوز الحد.
- الخسارة اليومية أو السحب الحالي/المتوقع يتجاوز الحد.
- الحساب في حالة `HALTED`.
- توجد صفقة متعارضة لنفس الرمز ولا تسمح السياسة بالتحوط.
- البيانات أو البصمات أو نسخة الإعداد غير مكتملة.

## 6. الحالات والأحداث

### حالات القرار

- `PENDING_VALIDATION`
- `APPROVED_FOR_PAPER`
- `REJECTED_LIMIT`
- `BLOCKED_DATA`
- `HALTED_DRAWDOWN`
- `HALTED_DAILY_LOSS`
- `CLOSED`

### أحداث السجل

- `CAPITAL_INITIALIZED`
- `RISK_CONFIG_ACCEPTED`
- `RISK_DECISION_CREATED`
- `EXPOSURE_RESERVED`
- `EXPOSURE_RELEASED`
- `CAPITAL_MARKED`
- `LIMIT_BREACH`
- `ACCOUNT_HALTED`
- `ACCOUNT_RESUMED`
- `CAPITAL_RECONCILED`

أحداث المخاطر تستخدم نفس مبدأ سجل المرحلة الثالثة: append-only، hash chain، وidempotency. لا يُحذف خرق أو يُستبدل؛ التصحيح يكون بحدث reconciliation مرتبط به.

## 7. إدارة رأس المال الافتراضي

تُحفظ ثلاثة أرصدة منفصلة حتى لا يختلط النقد مع الالتزام:

- `cash`: الرصيد غير المحجوز.
- `reserved_margin`: الالتزام النظري للمراكز المفتوحة.
- `equity`: رأس المال بعد الربح/الخسارة المحققة وغير المحققة عندما تتوفر أسعار صالحة.

يُمنع إنشاء مركز جديد إذا كان `cash - required_reserve` سالبًا أو إذا كان التعرض بعد الصفقة يتجاوز `max_gross_exposure_pct * equity`.

لا يسمح التصميم بالاقتراض أو الرافعة المالية إلا إذا أضيفت كمعلمة صريحة ومرجع قياس مستقل. الافتراضي هو عدم استخدام الرافعة.

## 8. القواعد الزمنية وإعادة التشغيل

قرار المخاطر لا يرى أي سعر بعد `decision_timestamp`. التسوية تستخدم فقط ما يسمح به عقد `paper_close_only_v1`. إعادة تشغيل نفس:

- signal snapshot
- price snapshot
- capital snapshot
- risk config
- policy/execution versions

يجب أن تنتج نفس `quantity`, `risk_decision`, `capital_snapshot` وhashes. تغيير أسعار بعد نهاية الأفق لا يغير نتيجة مغلقة.

## 9. مؤشرات المراقبة

### مؤشرات التعرض

- gross exposure وnet exposure.
- exposure utilization مقابل الحد.
- reserved margin.
- عدد المراكز المفتوحة.
- تركيز الرمز والاتجاه.

### مؤشرات الخطر

- planned risk per trade.
- aggregate open risk.
- realized وunrealized P&L.
- daily loss.
- current وmaximum drawdown.
- عدد الرفض حسب السبب.
- عدد وحجم خروقات الحدود.
- مدة بقاء الحساب في `HALTED`.

### مؤشرات جودة القرار

- قرارات بلا وقف.
- اختلاف وحدة القياس.
- نقص snapshot أو hash.
- اختلاف replay.
- رفض بسبب بيانات stale أو غير مرتبة.
- نسبة القرارات approved إلى blocked/rejected.

لا تُعرض هذه المؤشرات على أنها احتمالات نجاح أو توصيات؛ هي قياسات انضباط ومخاطر لمحاكاة ورقية.

## 10. تصميم واجهة المراقبة

يضاف تبويب **Risk & Capital Monitor** منفصل عن `Experimental Signals` و`CIO Gate`.

يعرض القسم العلوي حالة الحساب الورقي: `risk_state`, equity, cash, reserved margin, drawdown, daily P&L، مع تحذير واضح أن الأرقام محاكاة.

يعرض القسم الثاني جدول المراكز والقرارات: signal id، الاتجاه، الكمية الافتراضية، entry، stop، take profit، planned risk، exposure، وحالة القرار.

يعرض القسم الثالث مؤشرات الحدود: الاستخدام الحالي مقابل كل حد، سبب أول رفض، وأي حدث `HALTED`. ويعرض القسم الرابع سجل التدقيق: `risk_config_hash`, `capital_snapshot_id`, `source_event_hash`, policy version، ووقت الحساب.

كل مؤشر يعرض حجم العينة وحالة جودة (`RELIABLE`, `LOW_SAMPLE`, `BLOCKED`) ولا يسمح بزر في الواجهة بتجاوز حد أو استئناف الحساب دون حدث موثق.

## 11. الهيكل البرمجي المقترح

```text
paper_risk_models.py          # config, snapshots, risk decisions, violations
paper_risk_sizing.py          # deterministic stop-distance sizing
paper_risk_engine.py          # limit evaluation and capital transitions
paper_capital_ledger.py       # append-only capital/risk events
paper_risk_metrics.py         # exposure, drawdown, utilization, quality
scripts/run_paper_risk.py     # replay CLI
schemas/paper_risk_decision.schema.json
schemas/paper_capital_snapshot.schema.json
```

يُستحسن أن يستهلك `paper_risk_engine.py` مخرجات المرحلة الثالثة بدل تعديل `paper_execution.py` مباشرة. ويمكن لاحقًا جعل `PaperExecutionEngine` يطلب قرار المخاطر قبل `DECISION_CREATED`، مع إبقاء مسار التنفيذ الحتمي قابلًا للاختبار مستقلًا.

## 12. خطة التنفيذ

### 4A — عقود البيانات والإعداد

إنشاء الفئات والمخططات، تعريف الوحدات، حسابات البصمة، وقواعد التحقق من الإعدادات. لا يتم بعدُ تغيير حجم الصفقات القائمة.

### 4B — محرك الحجم والحدود

تنفيذ sizing بالمسافة إلى الوقف، وفحوص التعرض، وعدد المراكز، والخسارة اليومية، والسحب. كل مخرج يذكر السبب والأدلة والحد الذي تم اختباره.

### 4C — سجل رأس المال وإعادة التشغيل

إضافة capital ledger وsnapshots وreconciliation، ثم اختبارات idempotency والتسلسل الزمني وعدم تغيير النتائج بعد إضافة أسعار مستقبلية.

### 4D — تكامل Paper Execution

إدخال `RiskDecision` كشرط قبل فتح المركز. الإشارات المرفوضة تسجل ولا تنفذ، والصفقات المقبولة تستخدم `quantity` الافتراضية في المحاكاة.

### 4E — واجهة المراقبة والتقارير

إضافة تبويب Risk & Capital Monitor، وتصدير metrics/alerts، ومقارنة نتائج الإصدارات دون تعديل النتائج التاريخية.

## 13. معايير قبول المرحلة الرابعة

تُقبل المرحلة عندما:

- لا ينتج المحرك كمية عند غياب الوقف أو رأس المال أو وحدة القياس.
- لا تتجاوز الصفقة حد المخاطرة أو التعرض بعد قبولها.
- يعاد تشغيل نفس المدخلات بنفس الحجم والقرار والبصمة.
- ينتج السحب اليومي والسحب الأقصى من سجل قابل لإعادة الحساب.
- ينتقل الحساب إلى `HALTED` عند خرق حد صريح ولا يستأنف تلقائيًا.
- لا تؤثر نتائج المخاطر أو رأس المال في `calculate_cio_decision()` الرسمي.
- لا تُستخدم ثقة الوكيل الذاتية كاحتمال أو كحجم مركز دون معايرة مستقلة.
- كل نتيجة تحمل `paper_only=true` و`live_execution_allowed=false`.
- الإشارات المرفوضة والبيانات الناقصة قابلة للتدقيق ولا تتحول إلى أرباح أو خسائر مصطنعة.
