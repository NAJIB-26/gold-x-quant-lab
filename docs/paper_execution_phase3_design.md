# المرحلة الثالثة: إدارة ومراقبة التداول الورقي

## 1. الهدف والنطاق

تهدف المرحلة الثالثة إلى تحويل التنفيذ الورقي الحالي من دالة تنفيذ منفردة إلى **نظام سجل ومراقبة قابل للتدقيق**. يبقى النظام بحثيًا ومحاكاتيًا فقط؛ لا توجد أوامر حية، ولا اتصال بوسيط أو بورصة، ولا مسار يمكنه إرسال أوامر خارجية.

النطاق:

- استقبال الإشارات المكتملة والمؤهلة فقط.
- تحويل الإشارة إلى قرار ورقي قابل لإعادة الإنتاج.
- إنشاء سجل صفقة ورقية غير قابل للتعديل منطقيًا بعد الإغلاق.
- تتبع دورة حياة الصفقة من القبول حتى التسوية.
- حساب العائد والتكاليف والتعرض والسحب بصورة حتمية.
- مراقبة جودة البيانات، التأخير، الفشل، والانحراف عن السياسة.
- عرض مؤشرات المراقبة في Streamlit دون خلطها بقرار CIO الرسمي.

خارج النطاق:

- التنفيذ الحي.
- إدارة رأس مال حقيقي.
- تحسين تلقائي للأوزان أو المعلمات.
- اعتبار نتائج الورق دليلًا على صلاحية الاستثمار.

## 2. المبادئ غير القابلة للتفاوض

1. **Paper-only by construction:** كل سجل يحمل `paper_only=true` و`live_execution_allowed=false`، وأي مخالفة تؤدي إلى `BLOCKED`.
2. **الفصل بين الطبقات:** الإشارة، القرار، الأمر المحاكى، الصفقة، والنتيجة كيانات مختلفة.
3. **الحتمية:** نفس الإشارة ولقطة الأسعار والإعدادات تعطي نفس النتيجة.
4. **منع التسريب الزمني:** الدخول هو أول إغلاق بعد المرساة، ولا تُستخدم أسعار بعد نهاية الأفق في القرار أو الخروج.
5. **سجل append-only:** لا تُعدّل الصفقة المغلقة؛ التصحيح يكون بحدث تصحيحي مرتبط بالسجل الأصلي.
6. **الإغلاق الآمن:** نقص البيانات أو تكلفة غير صالحة أو حالة غير معروفة يمنع التسوية ولا يُستبدل بتخمين.
7. **استقلال CIO:** لوحة الورق تقيس قرارات البحث ولا تغير `CIO_GATE` أو القرار الرسمي.

## 3. دورة الحياة المقترحة

```text
ResearchSignal
      │ strict validation
      ▼
ELIGIBLE_SIGNAL ──(deduplication)──► PAPER_DECISION
                                         │ policy adapter
                                         ▼
                                   PAPER_ORDER_OPEN
                                         │ next observed close
                                         ▼
                                   POSITION_OPEN
                                         │ target / stop / horizon
                                         ▼
              ┌───────────────┬─────────┴──────────────┐
              ▼               ▼                        ▼
        EXIT_TARGET      EXIT_STOP                EXIT_HORIZON
              └───────────────┴─────────┬──────────────┘
                                        ▼
                                   SETTLED
                                        │ metrics
                                        ▼
                              MONITORED / ARCHIVED
```

حالات الفشل: `BLOCKED`, `INSUFFICIENT_DATA`, `INVALID_COSTS`, `DUPLICATE`, `DATA_QUALITY_ERROR`.

لا يجوز الانتقال من `BLOCKED` إلى `POSITION_OPEN` مباشرة. أي إعادة محاولة تنشئ حدثًا جديدًا وتحتفظ بسبب الحجب الأصلي.

## 4. الهيكل البرمجي المقترح

يُحافَظ على `paper_execution.py` كتطبيق حتمي منخفض المستوى، وتُضاف طبقات مستقلة:

```text
paper_execution.py                 # fill/exit calculation, existing deterministic core
paper_execution_models.py          # typed records and lifecycle states
paper_execution_ledger.py          # append-only events, ids, deduplication, manifests
paper_execution_service.py         # signal -> decision -> execution orchestration
paper_execution_metrics.py         # portfolio/trade/risk/quality aggregates
paper_execution_monitor.py         # freshness, failures, drift and alert rules
scripts/run_paper_monitor.py       # CLI for replay and monitoring
```

المرحلة التالية للتنفيذ يجب ألا تضع منطق المراقبة داخل `paper_execution.py`. هذا يحافظ على الاختبارات الحالية ويمنع خلط حساب العائد مع التخزين والتنبيهات.

## 5. الفئات الأساسية

### `PaperExecutionRun`

يمثل تشغيلًا واحدًا قابلًا لإعادة الإنتاج:

- `run_id`
- `created_at_utc`
- `input_snapshot_id`
- `signal_source`
- `policy_version`
- `execution_version`
- `fee_rate`
- `slippage_rate`
- `config_hash`
- `paper_only`
- `live_execution_allowed`

### `PaperOrder`

يمثل محاولة فتح أو إغلاق محاكاة، وليس صفقة نهائية:

- `order_id`
- `signal_id`
- `side`
- `quantity_model`
- `submitted_at`
- `eligible_fill_after`
- `fill_status`
- `fill_price`
- `data_timestamp`
- `reason`

### `PaperPosition`

يمثل التعرض المفتوح:

- `position_id`
- `signal_id`
- `direction`
- `entry_order_id`
- `entry_date`
- `entry_price`
- `take_profit`
- `stop_loss`
- `horizon_end`
- `status`

### `PaperSettlement`

يمثل النتيجة النهائية:

- `position_id`
- `exit_order_id`
- `exit_reason`
- `exit_date`
- `exit_price`
- `gross_return_pct`
- `fees_pct`
- `slippage_pct`
- `net_return_pct`
- `holding_bars`
- `settled_at_utc`
- `outcome_status`

### `PaperExecutionEvent`

سجل append-only لكل انتقال:

- `event_id`
- `run_id`
- `entity_id`
- `event_type`
- `event_time_utc`
- `source_timestamp`
- `payload`
- `previous_event_hash`
- `event_hash`

## 6. التحقق قبل إنشاء سجل صفقة

لا تُقبل الإشارة إلا إذا نجحت الشروط التالية:

- `ResearchSignal.validate()` بلا أخطاء.
- `paper_only=true`.
- `live_execution_allowed=false`.
- `signal_extraction.paper_execution_allowed=true`.
- `action` من مجموعة الأفعال المدعومة.
- الأفق موجود في خريطة الأفق المعتمدة.
- الأسعار موجبة والنطاق صالح.
- لا يوجد `signal_id` سابق في نفس `run_id` ونسخة السياسة.
- لقطة الأسعار تحتوي على إغلاق بعد تاريخ المرساة.
- رسوم الانزلاق والعمولة غير سالبة ومعلنة.

المرشح الجزئي و`NoActionDecision` يسجلان كحالات تشخيصية ولا ينشئان `PaperOrder`.

## 7. قواعد التنفيذ والتسوية

الإصدار الحالي `paper_close_only_v1` يبقى المرجع:

- لا يُستخدم إغلاق المرساة كسعر دخول.
- الدخول عند أول إغلاق ملاحظ بعد المرساة.
- الخروج عند أول تحقق لاحق للهدف أو الوقف.
- إذا لم يتحقق أي منهما، الخروج عند نهاية الأفق.
- لا يُستنتج ترتيب intraday من بيانات يومية.
- عند نقص نهاية الأفق تسجل الحالة `INSUFFICIENT_DATA`، ولا تُحسب خسارة أو ربح مكتمل.

يجب حفظ نسخة السياسة ونسخة التنفيذ مع كل نتيجة حتى يمكن مقارنة الإصدارات دون إعادة تفسير النتائج القديمة.

## 8. مؤشرات المراقبة

### مؤشرات دورة الحياة

- عدد الإشارات المستلمة.
- عدد المقبولة والمرفوضة والمكررة.
- معدل الانتقال من إشارة إلى قرار.
- معدل الفتح والإغلاق.
- متوسط زمن التسوية.
- عدد الحالات `INSUFFICIENT_DATA`.

### مؤشرات الأداء الورقي

- عدد الصفقات المكتملة.
- صافي العائد، المتوسط والوسيط.
- معدل النجاح مع فاصل Wilson عند توفر عدد كافٍ.
- الربح/الخسارة حسب الوكيل والمصدر والأفق والفعل.
- إجمالي الرسوم والانزلاق.
- السحب التراكمي وأقصى سحب.
- التعرض الزمني ومعدل دوران الورقة.
- النتائج مجمعة حسب نسخة السياسة ونسخة التنفيذ.

### مؤشرات الجودة والمخاطر

- نسبة الإشارات fallback والجزئية.
- عدد خروقات الترتيب الزمني.
- تغير hash للبيانات أو الإعدادات.
- تعارض الحالة أو الحدث المكرر.
- إشارات بلا أدلة أو بشرط فشل غير محدد.
- اختلاف نتائج إعادة التشغيل لنفس المدخلات.

لا تعرض هذه المؤشرات كاحتمالات معايرة أو كتوقعات مستقبلية دون عقد قياس مستقل.

## 9. التخزين والملفات

المسار المقترح لكل تشغيل:

```text
artifacts/<run_id>/paper/
├── execution_manifest.json
├── events.jsonl
├── orders.jsonl
├── positions.jsonl
├── settlements.jsonl
├── metrics.json
├── alerts.json
└── replay_hashes.json
```

`execution_manifest.json` يجب أن يحتوي على بصمات:

- الإشارات المدخلة.
- لقطة الأسعار.
- الإعدادات.
- السياسة.
- نسخة التنفيذ.
- قائمة الملفات والمخرجات.

لا تحفظ المفاتيح أو الأسرار في أي ملف من ملفات الورق.

## 10. تصميم المراقبة في Streamlit

يضاف تبويب مستقل باسم **Paper Execution Monitor** ولا يُدمج مع قرار CIO. يتكون من:

1. **Run selector:** اختيار `run_id` ونسخة التنفيذ.
2. **Lifecycle counters:** accepted, blocked, open, settled, insufficient data.
3. **Trade table:** signal id, agent, action, entry, exit, reason, net return, status.
4. **Performance view:** منحنى صافي العائد، السحب، وتوزيع النتائج.
5. **Quality panel:** fallback rate, missing data, duplicate events, replay consistency.
6. **Alerts:** أخطاء حتمية أو نقص بيانات، مع سبب وإجراء مقترح.
7. **Audit details:** hashes, timestamps, policy, fees, slippage, source.

كل بطاقة أداء تعرض بجانبها حجم العينة والحالة (`RELIABLE`, `LOW_SAMPLE`, `BLOCKED`) ولا تعرض رقمًا منفردًا بلا سياق.

## 11. خطة التنفيذ المرحلية

### 3A — النماذج والسجل

- إنشاء classes والـ enums.
- إضافة JSON Schemas.
- إنشاء ledger append-only مع idempotency.
- اختبارات انتقال الحالات والـ serialization.

### 3B — خدمة التنفيذ

- نقل orchestration من السكربت إلى service.
- استخدام `SignalExtractionResult` قبل `decision_from_research_signal`.
- حفظ manifest وevents وsettlements.
- اختبارات replay وعدم التسريب الزمني.

### 3C — المقاييس والمراقبة

- حساب trade metrics وrisk metrics وdata-quality metrics.
- إضافة حالات sample reliability.
- اختبارات تجميع حسب agent/action/horizon/policy.

### 3D — واجهة المراقبة

- إضافة تبويب Paper Execution Monitor.
- فلاتر ومقارنات الإصدارات.
- عرض التنبيهات وسجل التدقيق.
- عدم ربط أي عنصر UI بمسار تنفيذ حي.

### 3E — تحقق مستقل

- إعادة تشغيل نفس manifest ومقارنة hashes.
- اختبار تغييرات مستقبلية بعد نهاية الأفق.
- اختبار بيانات ناقصة ومكررة ومختلطة الترتيب.
- مراجعة بشرية قبل اعتبار أي نتيجة دليلًا بحثيًا.

## 12. معايير قبول المرحلة الثالثة

تعد المرحلة ناجحة عندما:

- لا يمكن للمرشح الجزئي إنشاء أمر ورقي.
- كل صفقة ورقية لها `signal_id`, `run_id`, policy/execution version وhashes.
- إعادة تشغيل المدخلات نفسها تنتج settlements متطابقة.
- إضافة أسعار بعد نهاية الأفق لا تغير الصفقة المغلقة.
- نقص البيانات ينتج حالة صريحة وليس عائدًا مصطنعًا.
- الأحداث المكررة لا تضاعف الصفقة.
- جميع المقاييس قابلة لإعادة الحساب من `events.jsonl`.
- القرار الرسمي لـ CIO لا يتغير بسبب أي نتيجة ورقية.
- `live_execution_allowed` يظل `false` في كل مخرجات المرحلة.

## 13. مخرجات التصميم

هذه الوثيقة هي عقد التصميم للمرحلة الثالثة. التنفيذ البرمجي التالي يجب أن يتم على دفعات صغيرة، كل دفعة مع اختبارات وحدات واختبارات replay، ثم تضاف واجهة المراقبة بعد ثبات السجل والمقاييس.
