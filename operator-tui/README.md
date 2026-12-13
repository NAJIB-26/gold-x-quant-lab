# Operator TUI (اختياري)

هذه حزمة تشغيل اختيارية لمختبر Gold X Quant Lab. المسار الأساسي يبقى Python/CrewAI وGitHub Actions؛ تثبيت هذه الحزمة أو تشغيلها لا يغير `CIO_GATE` ولا يفعّل تداولًا حيًا.

## الوظائف الحالية

```bash
cd operator-tui
npm run check
npm start
```

الأوامر المتاحة داخل الواجهة:

- `status` أو `report`: عرض ملخص أحدث تقرير يومي.
- `monitor`: تشغيل `scripts/run_monitoring_snapshot.py` فقط.
- `actions`: عرض آخر GitHub Actions عبر `gh` إن كان مثبتًا.
- `help` و`quit`.

يمكن تحديد مسار المستودع عند التشغيل:

```bash
GOLD_X_QUANT_ROOT=/tmp/gold_x_quant_lab npm start
```

## خيار OpenRouter Agent TUI

يمكن استخدام مهارة OpenRouter `create-agent-tui` كخيار ثانٍ مستقل لإنشاء واجهة وكيل تفاعلية، لكنها ليست dependency مطلوبة لهذه الحزمة وليست جزءًا من CI أو من القرار الرسمي. التثبيت اختياري وعلى مسؤول المشغل:

```bash
gh skill install OpenRouterTeam/skills create-agent-tui --scope project
```

هذه المهارة تصلح للتشخيص، استعراض الأدوات، وتجارب tool calling. لا تستخدمها لتجاوز `NO_GO` أو نقص البيانات، ولا تجعلها مصدرًا وحيدًا للنموذج. عند تشغيلها يجب توفير `OPENROUTER_API_KEY` من البيئة فقط، وعدم كتابة المفتاح في الملفات أو artifacts.

يوصى بتشغيلها في بيئة تطوير منفصلة وبسياسة أدوات read-only. إذا نفدت حصة OpenRouter أو رجع النموذج بمحتوى فارغ فلن تعالج المهارة ذلك؛ يبقى fallback متعدد المزودين في `llm_router.py` هو المسار المعتمد للمختبر.

## حدود أمان مقصودة

- لا توجد أوامر تداول أو اتصالات بوسيط.
- `paper_only=true` و`live_execution_allowed=false` هما الافتراضان الآمنان.
- لا يشغل المشغل CrewAI تلقائيًا.
- لا يكتب في `CIO_GATE` ولا يغير حدود المخاطر.
- فشل قراءة التقرير يظهر كفشل، وليس كقيم صفرية أو تقرير ناجح.

## مكانه في البنية

```text
Python/CrewAI + deterministic gates  ← المسار الأساسي
             │
             ├── GitHub Actions       ← التشغيل المجدول والتدقيق
             ├── Operator TUI         ← خيار تشغيل/مراقبة محلي read-only
             └── OpenRouter Agent TUI ← خيار تجريبي منفصل للـtool calling
```
