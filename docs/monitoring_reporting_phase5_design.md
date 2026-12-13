# المرحلة الخامسة: Monitoring & Daily Reporting

## 1. التعريف والنطاق

تضيف هذه المرحلة طبقة مراقبة تشغيلية وتقارير يومية فوق خطوط البيانات، سجل الإشارات، محرك التنفيذ الورقي، ومحرك المخاطر ورأس المال الافتراضي. كلمة «حية» هنا تعني مراقبة وصول البيانات وحالة التشغيل خلال نافذة المراقبة؛ ولا تعني تنفيذ أوامر حقيقية أو اتصالًا بوسيط.

الهدف هو الإجابة بصورة قابلة للتدقيق عن الأسئلة التالية:

- هل وصلت البيانات المطلوبة في وقتها وبجودة مقبولة؟
- هل عملت مراحل النظام كما هو متوقع؟
- هل توجد إشارات أو صفقات ورقية محجوبة أو عالقة؟
- هل تجاوزت المخاطر الافتراضية أي حد؟
- هل يمكن إعادة إنتاج التقرير من snapshot وسجل الأحداث؟
- ما الذي حدث خلال يوم التقرير، وما الذي لم يحدث بسبب نقص البيانات؟

خارج النطاق: التنفيذ الحي، إدارة أموال حقيقية، إرسال تنبيهات إلى جهات خارجية دون قناة مصرح بها، أو تغيير قرار CIO تلقائيًا.

## 2. المبادئ الرقابية

1. **Paper-only:** كل snapshot وalert وreport يحمل `paper_only=true` و`live_execution_allowed=false`.
2. **Point-in-time:** التقرير يستخدم البيانات المتاحة حتى `as_of_utc` فقط، ويفصل وقت الملاحظة عن وقت النشر.
3. **Fail closed:** البيانات المتأخرة أو غير الصالحة تنتج `BLOCKED` أو `DEGRADED` ولا تستبدل بقيم قديمة دون وسم freshness صريح.
4. **عدم الخلط:** التقارير تصف الحالة والأداء الورقي ولا تصدر موافقة استثمارية أو تعدل `CIO_GATE`.
5. **Reproducibility:** كل تقرير يحفظ hashes للمدخلات والإعدادات والأحداث والمخرجات.
6. **Idempotency:** إعادة إنشاء تقرير لنفس `report_date` و`input_snapshot_id` تعطي نفس المحتوى ونفس البصمة.
7. **الفصل بين alert وdecision:** التنبيه يصف خرقًا أو خطرًا؛ لا ينشئ صفقة ولا يغير حجمها تلقائيًا.
8. **تقليل البيانات الحساسة:** لا تحفظ مفاتيح API أو أسرار الاتصال أو بيانات شخصية في snapshots أو التقارير.

## 3. المعمارية المقترحة

```text
Data Sources / Artifacts
          │
          ▼
Freshness & Data Quality Checks
          │
          ├── DATA_STALE / DATA_INVALID ──► Alert + Degraded Report
          │
          ▼
Run / Signal / Paper Ledger Readers
          │
          ▼
Monitoring Snapshot Builder
          │
          ├── Pipeline Health
          ├── Paper Execution Health
          ├── Risk & Capital Health
          └── Model / Signal Quality
          │
          ▼
Alert Evaluator ──► Alert Ledger
          │
          ▼
Daily Report Builder ──► JSON + Markdown/HTML artifact
          │
          ▼
Audit Manifest + Report Hash
```

المراقبة تقرأ السجلات ولا تعدلها. أي إجراء تصحيحي ينتج event جديدًا في السجل المناسب.

## 4. وحدات التنفيذ المقترحة

```text
monitoring_models.py              # snapshot, health, alert, report contracts
monitoring_freshness.py            # freshness windows and timestamp checks
monitoring_quality.py              # missingness, duplicates, order, hash checks
monitoring_snapshot.py             # point-in-time aggregation
monitoring_alerts.py               # deterministic alert rules and severity
monitoring_reporting.py            # daily report builder and manifest
monitoring_store.py                # immutable snapshots/reports/alerts
scripts/run_monitoring_snapshot.py # one monitoring cycle
scripts/build_daily_report.py      # daily report replay/build
schemas/monitoring_snapshot.schema.json
schemas/monitoring_alert.schema.json
schemas/daily_report.schema.json
```

كل وحدة يجب أن تكون قابلة للاختبار دون Streamlit أو شبكة خارجية. واجهة Streamlit تعرض artifacts الناتجة ولا تعيد حسابًا مختلفًا عن CLI.

## 5. دورة المراقبة

### 5.1 إنشاء دورة

لكل دورة يُنشأ `monitoring_run_id` مع:

- `as_of_utc`.
- `report_date` والمنطقة الزمنية المعتمدة.
- قائمة مصادر الإدخال.
- حدود freshness.
- نسخة قواعد المراقبة.
- hashes للملفات المقروءة.

### 5.2 فحص freshness

لكل مصدر يسجل النظام:

- `observed_at_utc`.
- `source_timestamp`.
- `age_seconds`.
- `max_age_seconds`.
- `freshness_status`: `FRESH`, `STALE`, `MISSING`, `INVALID`.

لا يجوز اعتبار غياب البيانات «صفرًا» أو استخدام آخر قيمة دون تسجيل `fallback_used=true` وسببها. الافتراضي في القياسات الحساسة هو الحجب عند `STALE` أو `MISSING`.

### 5.3 فحص الجودة

يتحقق النظام من:

- ترتيب timestamps وعدم تكرارها.
- فجوات البيانات.
- قيم الإغلاق الموجبة.
- عدم وجود timestamps مستقبلية بالنسبة إلى `as_of_utc`.
- تطابق hash للمدخلات مع manifest.
- صلاحية JSON schemas.
- سلامة hash chain في execution/risk ledgers.
- اتساق الحالات، مثل settlement دون position opened.

### 5.4 تجميع snapshot

يُنتج snapshot واحدًا يضم حالة pipeline، execution، risk، capital، signals، وجودة البيانات. لا يغيّر snapshot أي سجل أصلي.

### 5.5 تقييم التنبيهات

تطبق القواعد الحتمية على snapshot. لكل alert:

- سبب قابل للفحص.
- threshold وactual value.
- severity.
- first_seen وlast_seen.
- `dedupe_key`.
- الإجراء المقترح، وهو تشخيصي فقط.

### 5.6 التقرير اليومي

يبنى التقرير بعد نهاية نافذة اليوم المحددة، أو يبقى `PARTIAL` إذا لم تنته النافذة أو كانت مدخلات أساسية متأخرة. لا يخفي التقرير الحالات الناقصة داخل متوسطات.

## 6. حالات الصحة

### حالة المصدر

`FRESH`, `STALE`, `MISSING`, `INVALID`, `BLOCKED`.

### حالة المكوّن

`HEALTHY`, `DEGRADED`, `BLOCKED`, `FAILED`, `NOT_RUN`.

### حالة التقرير

`COMPLETE`, `PARTIAL`, `BLOCKED`, `REPLAYED`.

### حالة التنبيه

`OPEN`, `ACKNOWLEDGED`, `RESOLVED`, `SUPPRESSED`.

لا يُسمح بحالة `RESOLVED` دون evidence event أو snapshot لاحق يثبت زوال الشرط.

## 7. قواعد التنبيه المقترحة

### البيانات

- مصدر أساسي `MISSING`.
- مصدر يتجاوز `max_age_seconds`.
- timestamps مستقبلية أو غير مرتبة.
- نسبة missingness تتجاوز الحد.
- اختلاف hash غير متوقع.

### التنفيذ الورقي

- صفقة عالقة بعد نهاية الأفق.
- settlement بلا position أو حدث خروج مفقود.
- تكرار signal أو event.
- replay ينتج hash مختلفًا.
- زيادة غير مفسرة في `BLOCKED` أو `INSUFFICIENT_DATA`.

### المخاطر ورأس المال

- `HALTED`.
- تجاوز drawdown أو daily loss.
- exposure utilization فوق threshold تحذيري.
- قرار approved بلا risk decision.
- snapshot رأس مال غير متسق أو غير قابل لإعادة البناء.

### جودة الإشارات

- ارتفاع partial/fallback extraction.
- إشارات بلا evidence أو failure condition.
- تغير غير معتاد في توزيع BUY/SELL/HOLD.
- نتائج ورقية قليلة لا تسمح باستنتاج موثوق.

مستويات الشدة المقترحة: `INFO`, `WARNING`, `ERROR`, `CRITICAL`. لا يعني `CRITICAL` تنفيذ إجراء مالي؛ يعني أن النظام يجب أن يحجب أو يطلب مراجعة بشرية.

## 8. التقرير اليومي

يتكون التقرير من الأقسام التالية:

1. **Executive status:** حالة التقرير، نطاق الزمن، جودة البيانات، والتنبيهات المفتوحة.
2. **Data health:** freshness، عدد الصفوف، الفجوات، hashes، والمصادر المحجوبة.
3. **Pipeline health:** runs، مراحل ناجحة/فاشلة، زمن التنفيذ، وسبب أي توقف.
4. **Signal health:** عدد الإشارات، canonical/fallback/partial/no-action، والتوزيع حسب الوكيل.
5. **Paper execution:** accepted، blocked، duplicate، settled، insufficient data، والعائد الورقي مع حجم العينة.
6. **Risk & capital:** equity الافتراضي، cash، exposure، drawdown، daily loss، وحالة `ACTIVE/HALTED`.
7. **Alerts and actions:** التنبيهات، الأدلة، والإجراء التشخيصي المقترح.
8. **Audit manifest:** الإصدارات، config hashes، input hashes، event hashes، وreport hash.
9. **Limitations:** ما لم يُقاس أو حُجب بسبب نقص البيانات.

لا يظهر التقرير «أداءً» دون تعريف الفترة، العملة، التكاليف، حجم العينة، وحالة الجودة.

## 9. التخزين والإصدارات

```text
artifacts/monitoring/<monitoring_run_id>/
├── monitoring_snapshot.json
├── alerts.jsonl
├── daily_report.json
├── daily_report.md
├── input_manifest.json
└── replay_manifest.json
```

التقارير اليومية append-only على مستوى `report_date` و`report_version`. إذا أعيد تشغيل اليوم بعد وصول بيانات متأخرة، يُنشأ `revision` جديد مرتبط بالتقرير السابق، ولا يُستبدل القديم بصمت.

## 10. تصميم واجهة Streamlit

يضاف تبويب **Monitoring & Daily Reporting** منفصل عن `CIO Gate`, `Experimental Signals`, و`Risk & Capital Monitor`.

يعرض التبويب:

- محدد `report_date` و`monitoring_run_id`.
- شريط صحة المصادر مع العمر والحد.
- بطاقات pipeline/execution/risk health.
- قائمة التنبيهات مع severity وسبب وevidence.
- رابط/عرض التقرير اليومي والإصدارات السابقة.
- زر إعادة بناء التقرير محليًا/بحثيًا فقط، مع حفظ revision.
- قسم audit يعرض hashes والنسخ.

لا يحتوي التبويب على زر إرسال أمر أو تغيير حد مالي مباشرة. تعديل حدود المراقبة يمر عبر ملف إعداد منسوب ومبصوم.

## 11. مراحل التنفيذ

### 5A — عقود الصحة والـ snapshots

إنشاء الفئات والمخططات، timestamp policy، freshness، input manifest، وsnapshot immutable.

### 5B — جودة البيانات والتنبيهات

تنفيذ قواعد freshness، data quality، ledger integrity، alerts، وdedupe keys مع اختبارات حالات stale/future/duplicate.

### 5C — التقرير اليومي

بناء JSON report وMarkdown report، دعم partial/blocked، revisions، hashes، وreplay.

### 5D — التكامل مع السجلات

قراءة execution ledger وcapital ledger وagent trace دون تغييرها، وتجميع مؤشرات موحدة مع مصادرها.

### 5E — واجهة المراقبة

إضافة تبويب Streamlit، الفلاتر، timeline، alert table، report viewer، وسجل التدقيق.

### 5F — التشغيل المجدول الآمن

يمكن تشغيل snapshot/report وفق جدولة مصرح بها، لكن يجب أن يفشل مغلقًا عند نقص credentials أو stale data. لا توجد جدولة لتنفيذ أوامر.

## 12. معايير القبول

تُقبل المرحلة الخامسة عندما:

- لا يستخدم التقرير timestamp مستقبليًا أو بيانات خارج `as_of_utc`.
- كل مصدر يحمل freshness status وhashًا أو سبب غيابه.
- البيانات المتأخرة تنتج `DEGRADED`/`BLOCKED` ولا تتحول إلى أرقام صفرية.
- كل alert قابل لإعادة الحساب من snapshot.
- إعادة بناء نفس التقرير تعطي نفس hash عند ثبات المدخلات.
- revision لا يحذف التقرير السابق.
- integrity failure في أي ledger يظهر كتـ alert واضح.
- التقرير يميز paper results عن القرار الرسمي لـ CIO.
- كل artifact يحمل `paper_only=true` و`live_execution_allowed=false`.
- لا توجد أي وظيفة في المرحلة ترسل أمرًا أو تعدل حدودًا مالية دون artifact إعداد جديد وموافقة صريحة خارج المحرك.
