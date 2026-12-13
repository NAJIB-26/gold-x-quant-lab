# أوامر تشغيل Gold X Quant Lab على GitHub

نفّذ الأوامر التالية في Terminal على جهازك، بالترتيب. هذه الأوامر ترفع الإصلاحات إلى GitHub وتشغّل الوكلاء داخل GitHub Actions، وليس داخل جهازك.

## 1. الانتقال إلى المشروع والتحقق من الملفات

```bash
cd /path/to/gold-x-quant-lab

# استبدل المسار السابق بمجلد المشروع الحقيقي، ثم تحقق:
git status
git log --oneline -3
```

يجب أن يظهر آخر commitين:

```text
0b91f80 Run quant lab and publish report on GitHub Actions
e7446d6 Fix Streamlit secret loading for agent startup
```

إذا كان المشروع موجوداً في المسار السابق داخل بيئة Manus، استخدم:

```bash
cd /home/ubuntu/gold-x-quant-lab
```

## 2. تثبيت GitHub CLI وتسجيل الدخول

تحقق أولاً:

```bash
gh --version
gh auth status
```

إذا لم يكن GitHub CLI مثبتاً على Ubuntu:

```bash
sudo apt update
sudo apt install -y gh
```

سجّل الدخول بحساب GitHub الذي يملك المستودع:

```bash
gh auth login
```

اختر بالترتيب:

```text
GitHub.com
HTTPS
Login with a web browser
```

بعد إتمام تسجيل الدخول تحقق:

```bash
gh auth status
```

## 3. ربط المستودع والتحقق من الفرع

```bash
git remote -v
git fetch origin main
git branch --show-current
```

إذا لم يكن remote مضبوطاً:

```bash
git remote add origin https://github.com/NAJIB-26/gold-x-quant-lab.git
```

إذا كان الفرع الحالي ليس `main`:

```bash
git switch main
```

## 4. رفع الإصلاحات إلى GitHub

نفّذ هذا الأمر لرفع commitي الإصلاح:

```bash
git push origin main
```

تحقق من أن GitHub وصل إلى آخر commit:

```bash
git fetch origin main
LOCAL_SHA=$(git rev-parse HEAD)
REMOTE_SHA=$(git rev-parse origin/main)
printf 'LOCAL:  %s\nREMOTE: %s\n' "$LOCAL_SHA" "$REMOTE_SHA"
test "$LOCAL_SHA" = "$REMOTE_SHA" && echo 'تم رفع الملفات بنجاح'
```

## 5. إضافة أسرار GitHub Actions بأمان

لا تضع المفاتيح داخل ملف Python أو README أو أمر ظاهر في سجل Terminal. استخدم أوامر الإدخال المخفي التالية، وأدخل القيم الحقيقية عند ظهور الطلب.

```bash
REPO='NAJIB-26/gold-x-quant-lab'

read -rsp 'أدخل FRED_API_KEY: ' FRED_API_KEY
printf '\n'
printf '%s' "$FRED_API_KEY" | gh secret set FRED_API_KEY --repo "$REPO"
unset FRED_API_KEY

read -rsp 'أدخل TWELVE_DATA_API_KEY: ' TWELVE_DATA_API_KEY
printf '\n'
printf '%s' "$TWELVE_DATA_API_KEY" | gh secret set TWELVE_DATA_API_KEY --repo "$REPO"
unset TWELVE_DATA_API_KEY

read -rsp 'أدخل OPENROUTER_API_KEY: ' OPENROUTER_API_KEY
printf '\n'
printf '%s' "$OPENROUTER_API_KEY" | gh secret set OPENROUTER_API_KEY --repo "$REPO"
unset OPENROUTER_API_KEY
```

إذا كنت تستخدم Gemini بدلاً من Groq:

```bash
read -rsp 'أدخل GEMINI_API_KEY: ' GEMINI_API_KEY
printf '\n'
printf '%s' "$GEMINI_API_KEY" | gh secret set GEMINI_API_KEY --repo "$REPO"
unset GEMINI_API_KEY
```

## 6. إضافة نموذج OpenRouter ثابت كمتغير مستودع

اختر نموذج OpenRouter مجانيًا محددًا يدعم `tools` و`tool_choice`. لا تستخدم `openrouter/free` لاختبار الاستقرار لأنه يختار نموذجًا متغيرًا. المثال الموصى به بعد التحقق من توفره:

```bash
read -rp 'أدخل اسم نموذج OpenRouter ثابت (مثال google/gemma-4-31b-it:free): ' MODEL_OPENROUTER
gh variable set MODEL_OPENROUTER --repo "$REPO" --body "$MODEL_OPENROUTER"
unset MODEL_OPENROUTER

gh variable set LLM_PROVIDER_ORDER --repo "$REPO" --body 'openrouter'
```

راجع الإعدادات دون إظهار قيم الأسرار:

```bash
gh secret list --repo "$REPO"
gh variable list --repo "$REPO"
```

## 7. تشغيل الوكلاء على GitHub Actions

شغّل سير العمل يدوياً:

```bash
gh workflow run quant-lab.yml --repo "$REPO" --ref main
```

اعرض آخر تشغيل واحصل على رقمه:

```bash
gh run list --repo "$REPO" --workflow quant-lab.yml --limit 1
RUN_ID=$(gh run list --repo "$REPO" --workflow quant-lab.yml --limit 1 --json databaseId --jq '.[0].databaseId')
echo "RUN_ID=$RUN_ID"
```

انتظر اكتمال التشغيل:

```bash
gh run watch "$RUN_ID" --repo "$REPO" --exit-status
```

إذا نجح التشغيل ستظهر نتيجة الوكلاء في سجل GitHub Actions. ولعرض السجل:

```bash
gh run view "$RUN_ID" --repo "$REPO" --log
```

## 8. تنزيل تقرير CIO من GitHub

ينشئ workflow ملفاً باسم `quant-lab-report.txt` ويرفعه كـ Artifact. لتنزيله:

```bash
mkdir -p github-reports
rm -rf github-reports/*
gh run download "$RUN_ID" --repo "$REPO" --dir github-reports
find github-reports -type f -maxdepth 3 -print
cat github-reports/*/quant-lab-report.txt 2>/dev/null || cat github-reports/quant-lab-report.txt
```

## 9. فحص سبب توقف الوكلاء عند فشل التشغيل

```bash
gh run view "$RUN_ID" --repo "$REPO"
gh run view "$RUN_ID" --repo "$REPO" --log-failed
```

الأخطاء الشائعة:

- `Missing data credentials`: أضف `FRED_API_KEY` و`TWELVE_DATA_API_KEY` كـGitHub Secrets.
- `Configure at least one LLM provider`: أضف مفتاح مزود LLM، واسم النموذج المقابل كـRepository Variable.
- `All configured LLM providers failed`: تحقق من صلاحية المفتاح واسم النموذج والحصة المتاحة لدى المزود.
- `RESOURCE_REQUEST`: لم يبدأ الوكلاء لأن مورداً مطلوباً غير متوفر. هذه نتيجة مقصودة لمنع اختلاق البيانات.

## 10. التحقق النهائي من حالة GitHub

```bash
gh repo view "$REPO" --web
gh run list --repo "$REPO" --workflow quant-lab.yml --limit 5
```

يكون النظام جاهزاً عندما يكون آخر تشغيل بحالة `completed` ونتيجة `success`، ويظهر Artifact يحتوي على تقرير CIO.

## ملاحظة مهمة

GitHub Actions يشغّل الوكلاء والتقارير على خادم GitHub. أما واجهة Streamlit فهي خدمة منفصلة، مثل Streamlit Community Cloud، وتقرأ ملفات المستودع والأسرار من إعداداتها. لا ترفع أي ملف `.env` أو أي مفتاح حقيقي إلى GitHub.
