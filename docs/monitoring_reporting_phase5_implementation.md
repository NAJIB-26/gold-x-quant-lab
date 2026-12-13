# تنفيذ المرحلة الخامسة: Monitoring & Daily Reporting

تم تنفيذ النواة 5A–5D فوق artifacts والسجلات الحالية. الوحدات لا تتصل بالشبكة ولا تعدل سجلات التنفيذ أو المخاطر.

## الوحدات

- `monitoring_models.py`: عقود snapshots وalerts وdaily reports.
- `monitoring_freshness.py`: فحص العمر، timestamps المستقبلية، وحالات `FRESH/STALE/MISSING/INVALID`.
- `monitoring_quality.py`: الترتيب، التكرار، missingness، القيم غير الصالحة، وسلامة hash chains.
- `monitoring_snapshot.py`: تجميع point-in-time snapshot وبصمة input manifest.
- `monitoring_alerts.py`: قواعد تنبيه حتمية وdedupe keys.
- `monitoring_reporting.py`: JSON وMarkdown مع report hash وlimitations.
- `monitoring_store.py`: تخزين append-only ومقاوم للاستبدال الصامت.

## تشغيل دورة محلية

أنشئ ملف JSON يضم `monitoring_run_id` و`as_of_utc` و`report_date` و`sources` و`components`، ثم شغّل:

```bash
python scripts/run_monitoring_snapshot.py \
  --input monitoring_input.json \
  --output artifacts/monitoring
```

ينتج النظام snapshot وalerts وdaily report، وكلها تحمل:

```text
paper_only=true
live_execution_allowed=false
```

## سياسة الحالات

- المصدر `MISSING` أو `INVALID` يحول snapshot إلى `BLOCKED`.
- المصدر `STALE` يحول الحالة إلى `DEGRADED` ولا يتحول إلى قيمة صفرية.
- timestamps المستقبلية والتكرارات تظهر كأخطاء جودة.
- تنبيه المخاطر لا يغير `CIO_GATE` ولا ينشئ صفقة.
- إعادة تشغيل نفس الدورة لا تستبدل snapshot أو تضيف تنبيهات مكررة.

يقرأ النظام آخر `daily_report.json` من `artifacts/monitoring` في تبويب **Monitoring & Daily Reporting** للعرض فقط.

## قراءة artifacts الفعلية والحسابات اليومية

`monitoring_readers.py` يقرأ أحدث:

- `XAU_USD.csv` مع hash وrow count وfreshness وفحوص الترتيب والتكرار.
- `run_manifest.json` و`agent_trace.json`.
- مخرجات `paper_execution` ويحسب accepted وblocked وduplicate وinsufficient-data وsettled والعائد الورقي.
- `risk-events.jsonl` ويتحقق من hash chain ويجمع أنواع الأحداث.

لا تُحوّل الملفات المفقودة إلى أصفار؛ تظهر كـ`MISSING` أو `NOT_RUN` وتدخل في `limitations`.

## التشغيل المجدول

أضيف workflow مستقل باسم `monitoring-daily.yml` يعمل يدويًا أو يوميًا وفق cron. يقوم فقط بتنزيل آخر artifact مكتمل من `quant-lab.yml`، ثم يبني snapshot والتقرير ويرفع artifacts المراقبة. لا يشغل CrewAI، ولا ينفذ Paper Execution، ولا يرسل أوامر حقيقية، ولا يغير `CIO_GATE`.

إذا تعذر تنزيل artifact أو لم يوجد تشغيل سابق، ينتج التقرير حالة ناقصة/محجوبة مع طلب مورد صريح بدل اختلاق بيانات.

## Operator TUI الاختياري

أضيفت حزمة `operator-tui/` كواجهة محلية اختيارية read-only. لا تدخل في GitHub Actions ولا في مسار CrewAI، ويمكن استخدامها لعرض آخر تقرير، تشغيل snapshot المراقبة يدويًا، أو قراءة حالة Actions عبر `gh`.

يمكن كذلك تثبيت مهارة `create-agent-tui` من OpenRouter اختياريًا لإنشاء واجهة وكيل تجريبية مستقلة. هذه المهارة ليست شرطًا لتشغيل المختبر، ولا تعالج حصص OpenRouter أو fallback متعدد المزودين. سياسة `operator-tui/agent-policy.json` تمنع اعتبارها مصدرًا وحيدًا للقرار وتبقي `paper_only=true` و`live_execution_allowed=false`.
