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

تقرأ واجهة Streamlit آخر `daily_report.json` من `artifacts/monitoring` في تبويب **Monitoring & Daily Reporting** للعرض فقط.
