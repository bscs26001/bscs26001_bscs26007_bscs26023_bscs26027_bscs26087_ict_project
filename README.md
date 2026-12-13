# Road safety maps

The app has three views: a Toronto street heatmap, a data-based hotspot review with optional nearby public street photos, and a map generator for CSV or Excel files.

## Run it on Windows

In PowerShell, open this folder and run:

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Use `py --list` if you need to see which Python versions are installed. Python 3.12 can be used instead by changing the first command to `py -3.12 -m venv .venv`.

## Street heatmap

The included Toronto killed-or-seriously-injured collision records contain road names and coordinates. Search a road or intersection, choose a crash type and years, and inspect recorded locations. Counts are historical reports and are not adjusted for traffic volume, so they are not a crash chance per journey.

## Map generator

The map generator accepts CSV and Excel files, including CSVs saved with common Windows encodings. With latitude and longitude it draws a geographic heatmap; a road or street column is optional. Without usable coordinates, it creates a category or numeric pattern chart. That fallback is non-geographic: the app does not invent crash locations from unrelated columns or model predictions.

## Hotspot review and nearby street photos

The review finds the circle with the most mapped crash records inside a selectable radius. It summarizes the road/location, crash-pattern, and year fields when the selected data includes them. When a pattern field is available, it compares that value's share inside the hotspot with its share outside the hotspot. These calculations run directly on the selected crash records. They do not send data to an AI provider and do not need Google Maps billing, OpenAI credentials, or Ollama installed.

The hotspot review shows crash records and nearby KartaView photos together. Its photo preview and on-device street-safety scan are separate parts of the same page. The photo selector checks nearby images first and lists only images the app can retrieve, retrying KartaView's alternate processed and thumbnail URLs and refreshing photo details when needed. The same retrieved image is then shown in the preview and passed to the local scan. Under the selector, the six-part review combines an on-device scene description and detected road users with the hotspot's aggregated crash categories, time, weather, and lighting when those fields exist. It separates visible observations from likely explanations and marks causes as unproven. Image and crash data are not sent to an AI inference service. The browser needs internet access to load the open-source vision models; the quantized scene-description weights are about 250 MB on first use and are cached by the browser for later reviews. If no supported KartaView image is available nearby, the crash-record review remains visible. The app credits KartaView imagery as required: © Grab and KartaView Contributors, CC BY-SA 4.0. See the [KartaView API information](https://kartaview.org/doc/faq) and [terms](https://kartaview.org/terms).

The app reports recorded patterns, not confirmed causes, individual travel risk, or engineering certification. Crash counts are not adjusted for traffic exposure, walking or cycling volumes, road length, or changes in reporting. Use them as a starting point for an on-site review and compare with traffic volumes, crossing design, visibility, speed, lighting, and traffic-control information before choosing an intervention.

## Data source

Toronto KSI records: [City of Toronto Open Data Portal](https://open.toronto.ca/dataset/motor-vehicle-collisions-involving-killed-or-seriously-injured-persons/), Open Government Licence – Toronto.

## Mobile use

This is a responsive web app. Host it online, then open its HTTPS address in a phone browser. It is not an Android APK or iOS App Store application. The hotspot calculations have no per-review AI charge; hosting and data transfer still depend on the hosting provider and its plan.

## Android app

An Android Studio project is in `android/`. Open that folder in Android Studio, allow Gradle sync, then run the `app` configuration on an Android device or emulator (Android 7.0 or later). To create an installable package, choose **Build → Build APK(s)**. The app includes its Toronto KSI dataset and keeps imported crash files and hotspot calculations on the device. It provides the street heatmap, hotspot review, CSV/XLSX map generator, nearby KartaView photos, and an on-device photo scan. Internet access is used for map tiles, the KartaView API and imagery, and the browser vision models; the first detailed scene-caption review downloads model weights to the device/browser cache.
