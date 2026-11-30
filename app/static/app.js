/* global L, Chart */
(() => {
  "use strict";

  const OFFLINE_KEY = "chacraclima_offline_snapshot_v1";

  const I18N = {
    es: {
      brandSub: "Microclima Agrícola · Cordillera Blanca",
      zonesTitle: "PARCELAS Y DISTRITOS (GRILLA 3 KM)",
      zonesHint: "Toca un distrito o haz clic directo en el mapa para inspeccionar su celda de 3 km",
      mapKicker: "MAPA MICROCLIMÁTICO 70×35 (3 KM)",
      mapTitlePrefix: "Distribución espacial",
      parcelKicker: "PARCELA SELECCIONADA",
      cmpIa: "NUESTRA IA 3 KM",
      cmpGfs: "GFS GLOBAL 27 KM",
      cmpDelta: "CORRECCIÓN FÍSICA",
      cmpSub: "vs. GFS global",
      covIa: "Territorio ≤ 0 °C (IA 3 km)",
      covGfs: "Detectado por GFS 27 km",
      nowT: "Ahora:",
      nowWind: "Viento:",
      copyWa: "Copiar alerta para WhatsApp / Junta de Regantes",
      physicsSummary: "¿Por qué nuestra IA 3 km corrige al GFS 27 km aquí?",
      chartKicker: "EVOLUCIÓN HORARIA (HORA DE LIMA)",
      chartTitle: "Comparativa 48 h · IA 3 km vs. GFS 27 km",
      winKicker: "BITÁCORA DE CAMPO (48 H)",
      winTitle: "Franjas críticas y estado offline",
      refresh: "Actualizar GFS",
      install: "Instalar App",
      syncOnline: "Sincronizado · Offline listo",
      syncOffline: "Sin señal · Caché local activo",
      aggBtn: "Resumen 48h",
      allHours: "Todas las 48 h",
      copiedOk: "Alerta copiada para pegar en WhatsApp",
      refreshedOk: "Pronóstico actualizado desde Open-Meteo",
      refreshErr: "Sin conexión nueva; mostrando último caché válido",
      thTime: "Hora Lima",
      thWind: "Viento / RH",
      thAct: "Acción",
      actFrost: "Helada",
      actSpray: "Fumigar",
      actWatch: "Vigilar",
      badgeRed: "ALERTA",
      badgeAmber: "VIGILAR",
      badgeGreen: "ÓPTIMO",
      sprayGood: "ÓPTIMA",
      sprayWarn: "LIMITADA",
      sprayBad: "EVITAR",
      irrOk: "ESTABLE",
      irrAct: "PROGRAMAR",
      frostHoursPrefix: "Horas ≤0°C:",
      frostDetail: "Mínima {t} · Viento {w} m/s · RH {rh}%",
      sprayBest: "Mejor franja diurna: {w}",
      sprayNone: "Sin franja segura en las próximas 48 h",
      vpdMean: "VPD promedio 48h: {v} kPa",
      footerFmt: "Cálculo: {dt} · Inferencia: {s}s ({dev}) · {n} checkpoints",
    },
    qu: {
      brandSub: "Allpa Pacha Qawana · Yuraq Urqu",
      zonesTitle: "CHACRAKUNA Y MARKAKUNA (3 KM)",
      zonesHint: "Markata ñitiy utaq mapapi kikinta ñitiy 3 km allpata qawanaykipaq",
      mapKicker: "ALLPA MAPA 70×35 (3 KM)",
      mapTitlePrefix: "Pacha rikchay",
      parcelKicker: "AKLLASQA CHACRA",
      cmpIa: "ÑUQAYKUPA IA 3 KM",
      cmpGfs: "GFS HATUN 27 KM",
      cmpDelta: "ALLIN ALLICHAY",
      cmpSub: "GFS 27 km-wan",
      covIa: "Qasa allpa ≤ 0 °C (IA 3 km)",
      covGfs: "GFS 27 km rikusqan",
      nowT: "Kunan:",
      nowWind: "Wayra:",
      copyWa: "WhatsApp-paq willakuyta kopiay",
      physicsSummary: "¿Imanasqataq IA 3 km aswan allin GFS 27 km-manta?",
      chartKicker: "HORAKUNA PURINAN (LIMA PACHA)",
      chartTitle: "48 hora tupachiy · IA 3 km vs. GFS 27 km",
      winKicker: "CHACRA QILLQA (48 H)",
      winTitle: "Chayamuq pachakuna · Mana señalpaq",
      refresh: "GFS musuqyachiy",
      install: "App churay",
      syncOnline: "Kachkanmi · Offline waqaychasqa",
      syncOffline: "Mana señal kanchu · Caché llamkachkan",
      aggBtn: "48h llapan",
      allHours: "Llapan 48 hora",
      copiedOk: "WhatsApp willakuy kopiasqañam",
      refreshedOk: "Open-Meteo musuqyachisqañam",
      refreshErr: "Mana señal kanchu; waqaychasqa caché rikuchkan",
      thTime: "Hora Lima",
      thWind: "Wayra / RH",
      thAct: "Ruray",
      actFrost: "Qasa",
      actSpray: "Hampiy",
      actWatch: "Qaway",
      badgeRed: "CHAYAMUN",
      badgeAmber: "QAWAKUY",
      badgeGreen: "ALLIN",
      sprayGood: "ALLIN",
      sprayWarn: "TAKSA",
      sprayBad: "AMA",
      irrOk: "ALLIN",
      irrAct: "QARPAY",
      frostHoursPrefix: "Qasa horakuna:",
      frostDetail: "Asllalla {t} · Wayra {w} m/s · Hoqo {rh}%",
      sprayBest: "Allin punchaw pacha: {w}",
      sprayNone: "Manam allin pacha kanchu 48 horaskama",
      vpdMean: "VPD chawpin 48h: {v} kPa",
      footerFmt: "Rurasqa: {dt} · Llamkay: {s}s ({dev}) · {n} redes",
    },
  };

  const state = {
    lang: "es",
    zoneId: "huaraz",
    row: null,
    col: null,
    layer: "ia", // ia | gfs | diff | dem
    variable: "tmin", // tmin | wind | rh
    hourIdx: null, // null = 48h summary
    metric: "temp", // temp | wind | rh | vpd
    forecast: null,
    mapData: null,
    leafletMap: null,
    rasterOverlay: null,
    selectedMarker: null,
    zoneMarkers: [],
    chart: null,
    deferredPrompt: null,
    staticSnap: null,
  };

  // --- Color palettes (high-contrast cartographic scales) ---
  function lerpColor(c1, c2, t) {
    const k = Math.max(0, Math.min(1, t));
    return [
      Math.round(c1[0] + (c2[0] - c1[0]) * k),
      Math.round(c1[1] + (c2[1] - c1[1]) * k),
      Math.round(c1[2] + (c2[2] - c1[2]) * k),
    ];
  }

  function sampleStops(stops, t) {
    const x = Math.max(0, Math.min(1, t)) * (stops.length - 1);
    const i = Math.min(stops.length - 2, Math.floor(x));
    return lerpColor(stops[i], stops[i + 1], x - i);
  }

  const PALETTES = {
    temp: [
      [30, 58, 138],   // deep frost blue
      [14, 165, 233],  // cold cyan
      [253, 224, 71],  // mild yellow
      [234, 88, 12],   // warm orange
    ],
    wind: [
      [240, 253, 244],
      [52, 211, 153],
      [245, 158, 11],
      [185, 28, 28],
    ],
    rh: [
      [254, 243, 199],
      [56, 189, 248],
      [29, 78, 216],
      [30, 27, 75],
    ],
    diff: [
      [29, 78, 216],   // IA colder than GFS
      [248, 250, 252], // ~0
      [194, 65, 12],   // IA warmer than GFS
    ],
    dem: [
      [22, 101, 52],   // low valley
      [163, 163, 128], // mid slope
      [120, 113, 108], // rock
      [248, 250, 252], // glacier peak
    ],
  };

  function showToast(msg) {
    const el = document.getElementById("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => el.classList.add("hidden"), 2600);
  }

  function updateConnectionBadge(isOffline) {
    const pill = document.getElementById("conn-pill");
    const lbl = document.getElementById("conn-label");
    const t = I18N[state.lang];
    if (isOffline || !navigator.onLine) {
      pill.className = "status-pill status-offline";
      lbl.textContent = t.syncOffline;
    } else {
      pill.className = "status-pill status-online";
      lbl.textContent = t.syncOnline;
    }
  }

  function saveOfflineSnapshot() {
    try {
      const payload = {
        savedAt: Date.now(),
        mapData: state.mapData,
        forecast: state.forecast,
      };
      localStorage.setItem(OFFLINE_KEY, JSON.stringify(payload));
    } catch (_e) {
      // ignore quota edge cases
    }
  }

  function loadOfflineSnapshot() {
    try {
      const raw = localStorage.getItem(OFFLINE_KEY);
      return raw ? JSON.parse(raw) : null;
    } catch (_e) {
      return null;
    }
  }

  // --- Leaflet Map & Grid Canvas Overlay ---
  function initMap(mapData) {
    if (state.leafletMap) return;
    const lats = mapData.lats;
    const lons = mapData.lons;
    const center = [(lats[0] + lats[lats.length - 1]) / 2, (lons[0] + lons[lons.length - 1]) / 2];

    const map = L.map("climate-map", {
      center,
      zoom: 9,
      minZoom: 8,
      maxZoom: 13,
      zoomControl: true,
    });

    // OpenStreetMap base layer (fails gracefully offline on warm paper background)
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "&copy; OpenStreetMap",
      opacity: 0.72,
    }).addTo(map);

    map.on("click", (e) => {
      if (!state.mapData) return;
      const r = nearestIdx(state.mapData.lats, e.latlng.lat);
      const c = nearestIdx(state.mapData.lons, e.latlng.lng);
      state.zoneId = null;
      state.row = r;
      state.col = c;
      fetchForecastForSelection();
    });

    state.leafletMap = map;
  }

  function nearestIdx(arr, val) {
    let best = 0;
    let minD = Infinity;
    for (let i = 0; i < arr.length; i++) {
      const d = Math.abs(arr[i] - val);
      if (d < minD) {
        minD = d;
        best = i;
      }
    }
    return best;
  }

  function renderRasterLayer(mapData) {
    if (!state.leafletMap) initMap(mapData);
    const lats = mapData.lats;
    const lons = mapData.lons;
    const rows = lats.length; // 70, row 0 = south
    const cols = lons.length; // 35, col 0 = west

    let grid;
    let vmin, vmax, stops, legTitle, gradientCss;
    if (state.layer === "dem") {
      grid = mapData.dem;
      vmin = 1500;
      vmax = 5600;
      stops = PALETTES.dem;
      legTitle = "Elevación DEM (m)";
      gradientCss = "linear-gradient(90deg, #166534, #A3A380, #78716C, #F8FAFC)";
    } else if (state.layer === "diff") {
      grid = mapData.ia_grid.map((row, r) => row.map((v, c) => v - mapData.gfs_grid[r][c]));
      vmin = -5.0;
      vmax = 5.0;
      stops = PALETTES.diff;
      legTitle = "IA 3 km − GFS 27 km";
      gradientCss = "linear-gradient(90deg, #1D4ED8, #F8FAFC, #C2410C)";
    } else {
      grid = state.layer === "gfs" ? mapData.gfs_grid : mapData.ia_grid;
      if (state.variable === "wind") {
        vmin = 0;
        vmax = 10;
        stops = PALETTES.wind;
        legTitle = "Viento (m/s)";
        gradientCss = "linear-gradient(90deg, #F0FDF4, #34D399, #F59E0B, #B91C1C)";
      } else if (state.variable === "rh") {
        vmin = 25;
        vmax = 100;
        stops = PALETTES.rh;
        legTitle = "Humedad (%)";
        gradientCss = "linear-gradient(90deg, #FEF3C7, #38BDF8, #1D4ED8, #1E1B4B)";
      } else {
        vmin = -5;
        vmax = 22;
        stops = PALETTES.temp;
        legTitle = state.hourIdx === null ? "Temp. mínima 48h (°C)" : "Temp. horaria (°C)";
        gradientCss = "linear-gradient(90deg, #1E3A8A, #0EA5E9, #FDE047, #EA580C)";
      }
    }

    const canvas = document.createElement("canvas");
    canvas.width = cols;
    canvas.height = rows;
    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(cols, rows);

    // En canvas y=0 es Norte (row=rows-1) y y=rows-1 es Sur (row=0)
    for (let r = 0; r < rows; r++) {
      const cy = rows - 1 - r;
      for (let c = 0; c < cols; c++) {
        const val = grid[r][c];
        const t = (val - vmin) / Math.max(vmax - vmin, 1e-6);
        const rgb = sampleStops(stops, t);
        const p = (cy * cols + c) * 4;
        img.data[p] = rgb[0];
        img.data[p + 1] = rgb[1];
        img.data[p + 2] = rgb[2];
        img.data[p + 3] = 178; // 70% opacity over terrain map
      }
    }
    ctx.putImageData(img, 0, 0);

    const dLat = Math.abs(lats[1] - lats[0]) * 0.5;
    const dLon = Math.abs(lons[1] - lons[0]) * 0.5;
    const bounds = [
      [lats[0] - dLat, lons[0] - dLon],
      [lats[rows - 1] + dLat, lons[cols - 1] + dLon],
    ];

    if (state.rasterOverlay) {
      state.rasterOverlay.setUrl(canvas.toDataURL());
      state.rasterOverlay.setBounds(bounds);
    } else {
      state.rasterOverlay = L.imageOverlay(canvas.toDataURL(), bounds, {
        opacity: 0.78,
        interactive: false,
      }).addTo(state.leafletMap);
      state.leafletMap.fitBounds(bounds, { padding: [8, 8] });
    }

    // Legend & coverage HUD
    document.getElementById("leg-min").textContent = `${vmin}${state.layer === "dem" ? "m" : ""}`;
    document.getElementById("leg-max").textContent = `${vmax}${state.layer === "dem" ? "m" : ""}`;
    document.getElementById("leg-title").textContent = legTitle;
    document.getElementById("legend-bar").style.background = gradientCss;
    document.getElementById("cov-ia-val").textContent = `${mapData.frost_pct_ia.toFixed(1)}%`;
    document.getElementById("cov-gfs-val").textContent = `${mapData.frost_pct_gfs.toFixed(1)}%`;
    document.getElementById("map-time-label").textContent = mapData.label_time;

    renderZoneMarkers(mapData.zones);
  }

  function renderZoneMarkers(zones) {
    if (!state.leafletMap) return;
    state.zoneMarkers.forEach((m) => state.leafletMap.removeLayer(m));
    state.zoneMarkers = [];

    zones.forEach((z) => {
      const color = z.risk === "red" ? "#DC2626" : z.risk === "amber" ? "#D97706" : "#16A34A";
      const isSelected = state.zoneId === z.id;
      const m = L.circleMarker([z.grid_lat, z.grid_lon], {
        radius: isSelected ? 7.5 : 5,
        color: "#161917",
        weight: isSelected ? 2.2 : 1.2,
        fillColor: color,
        fillOpacity: 0.95,
      })
        .bindTooltip(`${z.name} · ${z.tmin_ia_c}°C`, { direction: "top", offset: [0, -5] })
        .on("click", (ev) => {
          L.DomEvent.stopPropagation(ev);
          state.zoneId = z.id;
          state.row = z.row;
          state.col = z.col;
          fetchForecastForSelection();
        })
        .addTo(state.leafletMap);
      state.zoneMarkers.push(m);
    });
  }

  function updateSelectedPin(loc) {
    if (!state.leafletMap) return;
    if (state.selectedMarker) {
      state.selectedMarker.setLatLng([loc.lat, loc.lon]);
    } else {
      state.selectedMarker = L.circleMarker([loc.lat, loc.lon], {
        radius: 10,
        color: "#1B5E3A",
        weight: 2.5,
        fillColor: "#FFFFFF",
        fillOpacity: 0.35,
      }).addTo(state.leafletMap);
    }
  }

  // --- UI Renderers ---
  function renderZonesStrip(zones) {
    const strip = document.getElementById("zone-strip");
    strip.innerHTML = "";
    zones.forEach((z) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `zone-chip ${state.zoneId === z.id ? "active" : ""}`;
      btn.innerHTML = `
        <div class="zone-chip-top">
          <span class="zone-chip-name">${z.name.split(" (")[0]}</span>
          <span class="risk-dot risk-${z.risk}"></span>
        </div>
        <div class="zone-chip-meta mono">${z.elevation_m} m · mín ${z.tmin_ia_c.toFixed(1)} °C</div>
      `;
      btn.addEventListener("click", () => {
        state.zoneId = z.id;
        state.row = z.row;
        state.col = z.col;
        fetchForecastForSelection();
      });
      strip.appendChild(btn);
    });
  }

  function renderForecast(f) {
    state.forecast = f;
    const loc = f.location;
    const cmp = f.comparison;
    const al = f.alerts;
    const cur = f.current || {};
    const t = I18N[state.lang];

    document.getElementById("loc-name").textContent = loc.name;
    document.getElementById("loc-crops").textContent = loc.crops;
    document.getElementById("loc-elev").textContent = `${loc.elevation_m.toLocaleString("es-PE")} m`;
    document.getElementById("loc-coords").textContent = `${loc.lat.toFixed(3)}°, ${loc.lon.toFixed(3)}°`;

    document.getElementById("cmp-ia-tmin").textContent = `${cmp.ia_tmin_c.toFixed(1)} °C`;
    document.getElementById("cmp-ia-time").textContent = `${al.frost.tmin_time_lima}`;
    document.getElementById("cmp-gfs-tmin").textContent = `${cmp.gfs_tmin_c.toFixed(1)} °C`;
    document.getElementById("cmp-gfs-frost").textContent = `${t.frostHoursPrefix} IA ${cmp.frost_hours_ia} vs GFS ${cmp.frost_hours_gfs}`;

    const sign = cmp.delta_tmin_c > 0 ? "+" : "";
    document.getElementById("cmp-delta-val").textContent = `${sign}${cmp.delta_tmin_c.toFixed(1)} °C`;

    document.getElementById("now-t").textContent = `${cur.ia_t !== undefined ? cur.ia_t.toFixed(1) : "--"} °C`;
    document.getElementById("now-rh").textContent = `${cur.ia_rh !== undefined ? cur.ia_rh.toFixed(0) : "--"}%`;
    document.getElementById("now-wind").textContent = `${cur.ia_ws !== undefined ? cur.ia_ws.toFixed(1) : "--"} m/s`;
    document.getElementById("now-vpd").textContent = `${cur.ia_vpd !== undefined ? cur.ia_vpd.toFixed(2) : "--"} kPa`;

    // Frost card
    const cFrost = document.getElementById("card-frost");
    cFrost.className = `card alert-card alert-${al.frost.level}`;
    document.getElementById("frost-title").textContent = al.frost.title;
    document.getElementById("frost-badge").textContent =
      al.frost.level === "red" ? t.badgeRed : al.frost.level === "amber" ? t.badgeAmber : t.badgeGreen;
    document.getElementById("frost-stat").textContent = `${al.frost.tmin_ia_c.toFixed(1)} °C`;
    document.getElementById("frost-msg").textContent = al.frost.message;
    document.getElementById("frost-detail").textContent = t.frostDetail
      .replace("{t}", al.frost.tmin_time_lima)
      .replace("{w}", al.frost.tmin_wind_ms)
      .replace("{rh}", al.frost.tmin_rh);

    // Spray card
    const cSpray = document.getElementById("card-spray");
    cSpray.className = `card alert-card alert-${al.spraying.level}`;
    document.getElementById("spray-title").textContent = al.spraying.title;
    document.getElementById("spray-badge").textContent =
      al.spraying.level === "green" ? t.sprayGood : al.spraying.level === "amber" ? t.sprayWarn : t.sprayBad;
    document.getElementById("spray-stat").textContent = `${al.spraying.valid_hours} h`;
    document.getElementById("spray-msg").textContent = al.spraying.message;
    document.getElementById("spray-detail").textContent = al.spraying.best_window
      ? t.sprayBest.replace("{w}", al.spraying.best_window)
      : t.sprayNone;

    // Irrigation card
    const cIrr = document.getElementById("card-irr");
    cIrr.className = `card alert-card alert-${al.irrigation.level}`;
    document.getElementById("irr-title").textContent = al.irrigation.title;
    document.getElementById("irr-badge").textContent =
      al.irrigation.level === "green" ? t.irrOk : t.irrAct;
    document.getElementById("irr-stat").textContent = `VPD ${al.irrigation.vpd_max_kpa} kPa`;
    document.getElementById("irr-msg").textContent = al.irrigation.message;
    document.getElementById("irr-detail").textContent = t.vpdMean.replace("{v}", al.irrigation.vpd_mean_kpa);

    // Meta footer
    document.getElementById("footer-meta").textContent = t.footerFmt
      .replace("{dt}", f.meta.computed_at)
      .replace("{s}", f.meta.infer_sec)
      .replace("{dev}", f.meta.device.toUpperCase())
      .replace("{n}", f.meta.checkpoints);

    updateConnectionBadge(f.meta.offline_fallback);
    updateSelectedPin(loc);
    renderHourlyChart(f.hourly);
    renderCriticalTable(f.hourly, t);
  }

  function renderHourlyChart(hourly) {
    const canvas = document.getElementById("hourly-chart");
    if (!canvas || typeof Chart === "undefined") return;

    const labels = hourly.map((h) => h.time_lima);
    let ds1 = [], ds2 = [], label1 = "", label2 = "", yTitle = "";

    if (state.metric === "wind") {
      ds1 = hourly.map((h) => h.ia_ws);
      ds2 = hourly.map((h) => h.gfs_ws);
      label1 = "IA 3 km · Viento (m/s)";
      label2 = "GFS 27 km · Viento (m/s)";
      yTitle = "m/s";
    } else if (state.metric === "rh") {
      ds1 = hourly.map((h) => h.ia_rh);
      ds2 = hourly.map((h) => h.gfs_rh);
      label1 = "IA 3 km · Humedad (%)";
      label2 = "GFS 27 km · Humedad (%)";
      yTitle = "%";
    } else if (state.metric === "vpd") {
      ds1 = hourly.map((h) => h.ia_vpd);
      ds2 = hourly.map((h) => h.ia_dew);
      label1 = "VPD Estrés hídrico (kPa)";
      label2 = "Punto de rocío (°C)";
      yTitle = "kPa / °C";
    } else {
      ds1 = hourly.map((h) => h.ia_t);
      ds2 = hourly.map((h) => h.gfs_t);
      label1 = "IA 3 km · Temp (°C)";
      label2 = "GFS 27 km · Temp (°C)";
      yTitle = "°C";
    }

    if (state.chart) {
      state.chart.destroy();
    }

    state.chart = new Chart(canvas.getContext("2d"), {
      type: "line",
      data: {
        labels,
        datasets: [
          {
            label: label1,
            data: ds1,
            borderColor: "#1B5E3A",
            backgroundColor: "rgba(27, 94, 58, 0.10)",
            borderWidth: 2.3,
            pointRadius: 1.5,
            tension: 0.25,
            fill: true,
          },
          {
            label: label2,
            data: ds2,
            borderColor: "#64748B",
            borderDash: [5, 4],
            borderWidth: 1.8,
            pointRadius: 0,
            tension: 0.25,
            fill: false,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: {
          legend: {
            position: "top",
            align: "end",
            labels: { boxWidth: 14, font: { family: "Plus Jakarta Sans", size: 11 } },
          },
        },
        scales: {
          x: {
            ticks: { maxTicksLimit: 8, font: { family: "IBM Plex Mono", size: 10 } },
            grid: { display: false },
          },
          y: {
            title: { display: true, text: yTitle, font: { family: "IBM Plex Mono", size: 10 } },
            ticks: { font: { family: "IBM Plex Mono", size: 10 } },
            grid: { color: "#ECEAE2" },
          },
        },
      },
    });
  }

  function renderCriticalTable(hourly, t) {
    const tbody = document.getElementById("critical-tbody");
    tbody.innerHTML = "";
    // Sample every 6 hours + coldest hour + best spray hour
    const picks = new Set([0, 6, 12, 18, 24, 30, 36, 42]);
    let minIdx = 0;
    hourly.forEach((h, i) => {
      if (h.ia_t < hourly[minIdx].ia_t) minIdx = i;
    });
    picks.add(minIdx);
    const ordered = Array.from(picks).filter((i) => i < hourly.length).sort((a, b) => a - b);

    ordered.forEach((idx) => {
      const h = hourly[idx];
      let badge = `<span class="pill-mini pill-watch">${t.actWatch}</span>`;
      if (h.frost_risk) badge = `<span class="pill-mini pill-frost">${t.actFrost}</span>`;
      else if (h.spray_ok) badge = `<span class="pill-mini pill-spray">${t.actSpray}</span>`;

      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td class="mono">${h.time_lima}</td>
        <td class="mono"><strong>${h.ia_t.toFixed(1)} °C</strong></td>
        <td class="mono">${h.gfs_t.toFixed(1)} °C</td>
        <td class="mono">${h.ia_ws.toFixed(1)} m/s · ${h.ia_rh.toFixed(0)}%</td>
        <td>${badge}</td>
      `;
      tbody.appendChild(tr);
    });
  }

  function applyLanguageUI() {
    const t = I18N[state.lang];
    document.getElementById("brand-sub").textContent = t.brandSub;
    document.getElementById("lbl-zones-title").textContent = t.zonesTitle;
    document.getElementById("lbl-zones-hint").textContent = t.zonesHint;
    document.getElementById("lbl-map-kicker").textContent = t.mapKicker;
    document.getElementById("lbl-parcel-kicker").textContent = t.parcelKicker;
    document.getElementById("lbl-cmp-ia").textContent = t.cmpIa;
    document.getElementById("lbl-cmp-gfs").textContent = t.cmpGfs;
    document.getElementById("lbl-cmp-delta").textContent = t.cmpDelta;
    document.getElementById("lbl-cmp-sub").textContent = t.cmpSub;
    document.getElementById("lbl-cov-ia").textContent = t.covIa;
    document.getElementById("lbl-cov-gfs").textContent = t.covGfs;
    document.getElementById("lbl-now-t").textContent = t.nowT;
    document.getElementById("lbl-now-wind").textContent = t.nowWind;
    document.getElementById("lbl-copy-wa").textContent = t.copyWa;
    document.getElementById("lbl-physics-summary").textContent = t.physicsSummary;
    document.getElementById("lbl-chart-kicker").textContent = t.chartKicker;
    document.getElementById("lbl-chart-title").textContent = t.chartTitle;
    document.getElementById("lbl-win-kicker").textContent = t.winKicker;
    document.getElementById("lbl-win-title").textContent = t.winTitle;
    document.getElementById("lbl-refresh").textContent = t.refresh;
    document.getElementById("lbl-install").textContent = t.install;
    document.getElementById("btn-map-agg").textContent = t.aggBtn;
    document.getElementById("th-time").textContent = t.thTime;
    document.getElementById("th-wind").textContent = t.thWind;
    document.getElementById("th-act").textContent = t.thAct;
    if (state.hourIdx === null) {
      document.getElementById("slider-readout").textContent = t.allHours;
    }
    updateConnectionBadge(state.forecast ? state.forecast.meta.offline_fallback : false);
  }

  // --- Static Snapshot Engine (Vercel CDN fallback sin backend Python) ---
  function utcStrToLimaParts(tUtc) {
    const y = Number(tUtc.slice(0, 4));
    const m = Number(tUtc.slice(4, 6)) - 1;
    const d = Number(tUtc.slice(6, 8));
    const h = Number(tUtc.slice(8, 10));
    const dt = new Date(Date.UTC(y, m, d, h - 5, 0, 0));
    const dd = String(dt.getUTCDate()).padStart(2, "0");
    const mm = String(dt.getUTCMonth() + 1).padStart(2, "0");
    const hh = String(dt.getUTCHours()).padStart(2, "0");
    return { str: `${dd}/${mm} ${hh}:00`, hhmm: `${hh}:00`, hour: dt.getUTCHours() };
  }

  function buildStaticMapPayload(snap, hourIdx, variable) {
    const [H, R, C] = snap.shape;
    const stride = R * C;
    const iaGrid = Array.from({ length: R }, () => Array(C).fill(0));
    const gfsGrid = Array.from({ length: R }, () => Array(C).fill(0));
    const iaTminGrid = Array.from({ length: R }, () => Array(C).fill(99));
    const gfsTminGrid = Array.from({ length: R }, () => Array(C).fill(99));

    const iaSrc = variable === "wind" ? snap.ia_ws10 : variable === "rh" ? snap.ia_rh : snap.ia_tc10;
    const gfsSrc = variable === "wind" ? snap.gfs_ws10 : variable === "rh" ? snap.gfs_rh : snap.gfs_tc10;
    const scale = variable === "rh" ? 1 : 0.1;

    let labelTime;
    if (hourIdx !== null && hourIdx !== undefined) {
      const hi = Math.max(0, Math.min(H - 1, Number(hourIdx)));
      labelTime = utcStrToLimaParts(snap.times_utc[hi]).str;
      const base = hi * stride;
      for (let r = 0; r < R; r++) {
        for (let c = 0; c < C; c++) {
          const p = base + r * C + c;
          iaGrid[r][c] = Number((iaSrc[p] * scale).toFixed(2));
          gfsGrid[r][c] = Number((gfsSrc[p] * scale).toFixed(2));
          iaTminGrid[r][c] = Number((snap.ia_tc10[p] * 0.1).toFixed(2));
          gfsTminGrid[r][c] = Number((snap.gfs_tc10[p] * 0.1).toFixed(2));
        }
      }
    } else {
      labelTime = `Mínima / pico ${H} h`;
      for (let r = 0; r < R; r++) {
        for (let c = 0; c < C; c++) {
          let iaVal = variable === "wind" ? -99 : variable === "rh" ? 0 : 999;
          let gfsVal = iaVal;
          let iaTmin = 999;
          let gfsTmin = 999;
          for (let h = 0; h < H; h++) {
            const p = h * stride + r * C + c;
            const iv = iaSrc[p] * scale;
            const gv = gfsSrc[p] * scale;
            if (variable === "wind") {
              if (iv > iaVal) iaVal = iv;
              if (gv > gfsVal) gfsVal = gv;
            } else if (variable === "rh") {
              iaVal += iv / H;
              gfsVal += gv / H;
            } else {
              if (iv < iaVal) iaVal = iv;
              if (gv < gfsVal) gfsVal = gv;
            }
            const itc = snap.ia_tc10[p] * 0.1;
            const gtc = snap.gfs_tc10[p] * 0.1;
            if (itc < iaTmin) iaTmin = itc;
            if (gtc < gfsTmin) gfsTmin = gtc;
          }
          iaGrid[r][c] = Number(iaVal.toFixed(2));
          gfsGrid[r][c] = Number(gfsVal.toFixed(2));
          iaTminGrid[r][c] = Number(iaTmin.toFixed(2));
          gfsTminGrid[r][c] = Number(gfsTmin.toFixed(2));
        }
      }
    }

    let cntIa = 0;
    let cntGfs = 0;
    for (let r = 0; r < R; r++) {
      for (let c = 0; c < C; c++) {
        if (iaTminGrid[r][c] <= 0) cntIa++;
        if (gfsTminGrid[r][c] <= 0) cntGfs++;
      }
    }

    const zones = snap.zones.map((z) => {
      let zmin = 999;
      let gmin = 999;
      for (let h = 0; h < H; h++) {
        const p = h * stride + z.row * C + z.col;
        const itc = snap.ia_tc10[p] * 0.1;
        const gtc = snap.gfs_tc10[p] * 0.1;
        if (itc < zmin) zmin = itc;
        if (gtc < gmin) gmin = gtc;
      }
      return {
        ...z,
        tmin_ia_c: Number(zmin.toFixed(1)),
        tmin_gfs_c: Number(gmin.toFixed(1)),
        risk: zmin <= 0 ? "red" : zmin <= 2.5 ? "amber" : "green",
      };
    });

    return {
      shape: [R, C],
      lats: snap.lats,
      lons: snap.lons,
      dem: snap.dem,
      ia_grid: iaGrid,
      gfs_grid: gfsGrid,
      ia_tmin_grid: iaTminGrid,
      gfs_tmin_grid: gfsTminGrid,
      unit: variable === "wind" ? "m/s" : variable === "rh" ? "%" : "°C",
      variable,
      label_time: labelTime,
      frost_pct_ia: Number(((cntIa / stride) * 100).toFixed(1)),
      frost_pct_gfs: Number(((cntGfs / stride) * 100).toFixed(1)),
      zones,
    };
  }

  function buildStaticForecast(snap, row, col, lang, zoneName, zoneCrops) {
    const [H, R, C] = snap.shape;
    const stride = R * C;
    const rr = Math.max(0, Math.min(R - 1, Number(row)));
    const cc = Math.max(0, Math.min(C - 1, Number(col)));
    const txt = snap.texts[lang === "qu" ? "qu" : "es"];

    const hourly = [];
    let tminIdx = 0;
    let iaAbsMin = 999;
    let gfsAbsMin = 999;
    let frostHoursIa = 0;
    let frostHoursGfs = 0;
    let vpdMax = 0;
    let vpdSum = 0;
    const sprayIndices = [];

    for (let h = 0; h < H; h++) {
      const p = h * stride + rr * C + cc;
      const iaT = snap.ia_tc10[p] * 0.1;
      const iaRh = Math.max(1, Math.min(100, snap.ia_rh[p]));
      const iaWs = snap.ia_ws10[p] * 0.1;
      const gfsT = snap.gfs_tc10[p] * 0.1;
      const gfsRh = Math.max(1, Math.min(100, snap.gfs_rh[p]));
      const gfsWs = snap.gfs_ws10[p] * 0.1;

      const es = 0.6108 * Math.exp((17.27 * iaT) / Math.max(iaT + 237.3, 40));
      const vpd = Math.max(0, es * (1 - iaRh / 100));
      const gamma = Math.log(iaRh / 100) + (17.27 * iaT) / Math.max(iaT + 237.3, 40);
      const dew = (237.3 * gamma) / Math.max(17.27 - gamma, 0.5);

      const lp = utcStrToLimaParts(snap.times_utc[h]);
      const sprayDay =
        iaWs >= 0.8 &&
        iaWs <= 4.0 &&
        iaRh >= 45 &&
        iaRh <= 85 &&
        iaT >= 5 &&
        iaT <= 25 &&
        vpd <= 1.8 &&
        lp.hour >= 6 &&
        lp.hour <= 17;

      if (iaT < iaAbsMin) {
        iaAbsMin = iaT;
        tminIdx = h;
      }
      if (gfsT < gfsAbsMin) gfsAbsMin = gfsT;
      if (iaT <= 0.5) frostHoursIa++;
      if (gfsT <= 0.5) frostHoursGfs++;
      if (vpd > vpdMax) vpdMax = vpd;
      vpdSum += vpd;
      if (sprayDay) sprayIndices.push(h);

      hourly.push({
        time_utc: snap.times_utc[h],
        time_lima: lp.str,
        hhmm: lp.hhmm,
        ia_t: Number(iaT.toFixed(1)),
        ia_rh: iaRh,
        ia_ws: Number(iaWs.toFixed(1)),
        ia_dew: Number(dew.toFixed(1)),
        ia_vpd: Number(vpd.toFixed(2)),
        gfs_t: Number(gfsT.toFixed(1)),
        gfs_rh: gfsRh,
        gfs_ws: Number(gfsWs.toFixed(1)),
        spray_ok: sprayDay,
        frost_risk: iaT <= 2.0,
      });
    }

    const minH = hourly[tminIdx];
    const radiative = minH.ia_t <= 2.8 && minH.ia_ws <= 2.5;
    let frostLevel = "green";
    let frostMsg = txt.frost_green;
    if (minH.ia_t <= 0) {
      frostLevel = "red";
      frostMsg = txt.frost_red;
    } else if (minH.ia_t <= 2.5 || radiative) {
      frostLevel = "amber";
      frostMsg = txt.frost_amber;
    }

    let bestSprayWindow = null;
    if (sprayIndices.length > 0) {
      let bestBlock = [sprayIndices[0]];
      let cur = [sprayIndices[0]];
      for (let i = 1; i < sprayIndices.length; i++) {
        if (sprayIndices[i] === sprayIndices[i - 1] + 1) cur.push(sprayIndices[i]);
        else cur = [sprayIndices[i]];
        if (cur.length > bestBlock.length) bestBlock = cur;
      }
      bestSprayWindow = `${hourly[bestBlock[0]].time_lima} – ${hourly[bestBlock[bestBlock.length - 1]].hhmm}`;
    }
    const sprayLevel = sprayIndices.length === 0 ? "red" : bestSprayWindow && sprayIndices.length >= 3 ? "green" : "amber";
    const sprayMsg = sprayLevel === "green" ? txt.spray_good : sprayLevel === "amber" ? txt.spray_warn : txt.spray_bad;

    const vpdMean = vpdSum / H;
    let irrLevel = "green";
    let irrMsg = txt.irr_ok;
    if (frostLevel === "red") {
      irrLevel = "amber";
      irrMsg = txt.irr_anti;
    } else if (vpdMax >= 1.8 || vpdMean >= 0.95) {
      irrLevel = "amber";
      irrMsg = txt.irr_high;
    }

    const elev = snap.dem[rr][cc];
    const lat = snap.lats[rr];
    const lon = snap.lons[cc];
    const label = zoneName || `Punto (${lat.toFixed(3)}, ${lon.toFixed(3)})`;
    const waText =
      lang === "qu"
        ? `*ChacraClima 3K · ${label} (${elev} m)*\n• Qasa: ${minH.ia_t.toFixed(1)} °C (${minH.time_lima})\n• Hampi pacha: ${bestSprayWindow || "Mana allinchu"}\n• Yuyaychay: ${frostMsg}\n_IA 3 km (Los ByteChofas)_`
        : `*ChacraClima 3K · ${label} (${elev} m)*\n• Mínima IA 3 km: ${minH.ia_t.toFixed(1)} °C el ${minH.time_lima} (GFS 27 km: ${gfsAbsMin.toFixed(1)} °C)\n• Helada: ${frostMsg}\n• Mejor fumigación: ${bestSprayWindow || "Evitar próximas 48 h por viento/humedad"}\n_Modelo v5_v3 · Los ByteChofas_`;

    return {
      location: {
        name: label,
        row: rr,
        col: cc,
        lat: Number(lat.toFixed(4)),
        lon: Number(lon.toFixed(4)),
        elevation_m: elev,
        crops: zoneCrops || "Agricultura de ladera / valle andino",
      },
      meta: { ...snap.meta, offline_fallback: false },
      current: hourly[0] || {},
      alerts: {
        frost: {
          level: frostLevel,
          title: txt.frost_title,
          message: frostMsg,
          tmin_ia_c: Number(minH.ia_t.toFixed(1)),
          tmin_time_lima: minH.time_lima,
          tmin_wind_ms: Number(minH.ia_ws.toFixed(1)),
          tmin_rh: Math.round(minH.ia_rh),
          radiative_regime: radiative,
          frost_hours_ia: frostHoursIa,
        },
        spraying: {
          level: sprayLevel,
          title: txt.spray_title,
          message: sprayMsg,
          best_window: bestSprayWindow,
          valid_hours: sprayIndices.length,
        },
        irrigation: {
          level: irrLevel,
          title: txt.irrigation_title,
          message: irrMsg,
          vpd_max_kpa: Number(vpdMax.toFixed(2)),
          vpd_mean_kpa: Number(vpdMean.toFixed(2)),
        },
      },
      comparison: {
        gfs_tmin_c: Number(gfsAbsMin.toFixed(1)),
        gfs_tmin_at_ia_min_c: Number(minH.gfs_t.toFixed(1)),
        ia_tmin_c: Number(minH.ia_t.toFixed(1)),
        delta_tmin_c: Number((minH.ia_t - gfsAbsMin).toFixed(1)),
        frost_hours_gfs: frostHoursGfs,
        frost_hours_ia: frostHoursIa,
      },
      whatsapp_text: waText,
      hourly,
    };
  }

  // --- Data Fetchers ---
  async function loadBootstrap() {
    try {
      const qs = new URLSearchParams({
        zone_id: state.zoneId || "huaraz",
        lang: state.lang,
        variable: state.variable,
      });
      const resp = await fetch(`/api/bootstrap?${qs.toString()}`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      state.staticSnap = null;
      state.mapData = data.map;
      state.row = data.forecast.location.row;
      state.col = data.forecast.location.col;
      renderZonesStrip(data.map.zones);
      renderRasterLayer(data.map);
      renderForecast(data.forecast);
      saveOfflineSnapshot();
    } catch (_err) {
      // Fallback estático automático para despliegue en Vercel (sin backend PyTorch)
      try {
        const sResp = await fetch("/static/snapshot.json");
        if (!sResp.ok) throw new Error("no static snapshot");
        const snap = await sResp.json();
        state.staticSnap = snap;
        const z = snap.zones.find((item) => item.id === (state.zoneId || "huaraz")) || snap.zones[0];
        state.zoneId = z.id;
        state.row = z.row;
        state.col = z.col;
        const mapData = buildStaticMapPayload(snap, state.hourIdx, state.variable);
        const forecast = buildStaticForecast(snap, z.row, z.col, state.lang, z.name, z.crops);
        state.mapData = mapData;
        renderZonesStrip(mapData.zones);
        renderRasterLayer(mapData);
        renderForecast(forecast);
        saveOfflineSnapshot();
        return;
      } catch (_staticErr) {
        const cached = loadOfflineSnapshot();
        if (cached) {
          state.mapData = cached.mapData;
          renderZonesStrip(cached.mapData.zones);
          renderRasterLayer(cached.mapData);
          renderForecast(cached.forecast);
          updateConnectionBadge(true);
          showToast(I18N[state.lang].refreshErr);
        }
      }
    }
  }

  async function fetchForecastForSelection() {
    if (state.staticSnap) {
      const z = state.zoneId ? state.staticSnap.zones.find((item) => item.id === state.zoneId) : null;
      const r = z ? z.row : state.row;
      const c = z ? z.col : state.col;
      const data = buildStaticForecast(state.staticSnap, r, c, state.lang, z ? z.name : null, z ? z.crops : null);
      if (state.mapData) {
        renderZonesStrip(state.mapData.zones);
        renderZoneMarkers(state.mapData.zones);
      }
      renderForecast(data);
      saveOfflineSnapshot();
      return;
    }
    try {
      const qs = new URLSearchParams({ lang: state.lang });
      if (state.zoneId) qs.set("zone_id", state.zoneId);
      else {
        qs.set("row", String(state.row));
        qs.set("col", String(state.col));
      }
      const resp = await fetch(`/api/forecast?${qs.toString()}`);
      if (!resp.ok) throw new Error("fetch error");
      const data = await resp.json();
      if (state.mapData) {
        renderZonesStrip(state.mapData.zones);
        renderZoneMarkers(state.mapData.zones);
      }
      renderForecast(data);
      saveOfflineSnapshot();
    } catch (_err) {
      showToast(I18N[state.lang].refreshErr);
      updateConnectionBadge(true);
    }
  }

  async function fetchMapSlice() {
    if (state.staticSnap) {
      const mapData = buildStaticMapPayload(state.staticSnap, state.hourIdx, state.variable);
      state.mapData = mapData;
      renderZonesStrip(mapData.zones);
      renderRasterLayer(mapData);
      saveOfflineSnapshot();
      return;
    }
    try {
      const qs = new URLSearchParams({ variable: state.variable });
      if (state.hourIdx !== null) qs.set("hour_idx", String(state.hourIdx));
      const resp = await fetch(`/api/map?${qs.toString()}`);
      if (!resp.ok) throw new Error("map error");
      const mapData = await resp.json();
      state.mapData = mapData;
      renderZonesStrip(mapData.zones);
      renderRasterLayer(mapData);
      saveOfflineSnapshot();
    } catch (_err) {
      showToast(I18N[state.lang].refreshErr);
    }
  }

  // --- Event Wiring ---
  function wireEvents() {
    document.querySelectorAll("#lang-switch .lang-btn, .lang-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.lang = btn.dataset.lang;
        document.querySelectorAll(".lang-btn").forEach((b) => b.classList.toggle("active", b === btn));
        applyLanguageUI();
        fetchForecastForSelection();
      });
    });

    document.querySelectorAll("#layer-seg .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.layer = btn.dataset.layer;
        document.querySelectorAll("#layer-seg .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        if (state.mapData) renderRasterLayer(state.mapData);
      });
    });

    document.getElementById("var-select").addEventListener("change", (e) => {
      state.variable = e.target.value;
      fetchMapSlice();
    });

    document.getElementById("btn-map-agg").addEventListener("click", () => {
      state.hourIdx = null;
      document.getElementById("btn-map-agg").classList.add("active");
      document.getElementById("slider-readout").textContent = I18N[state.lang].allHours;
      fetchMapSlice();
    });

    document.getElementById("hour-slider").addEventListener("input", (e) => {
      const hi = Number(e.target.value);
      state.hourIdx = hi;
      document.getElementById("btn-map-agg").classList.remove("active");
      if (state.forecast && state.forecast.hourly[hi]) {
        document.getElementById("slider-readout").textContent = state.forecast.hourly[hi].time_lima;
      } else {
        document.getElementById("slider-readout").textContent = `+${hi} h`;
      }
      fetchMapSlice();
    });

    document.querySelectorAll("#chart-seg .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.metric = btn.dataset.metric;
        document.querySelectorAll("#chart-seg .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        if (state.forecast) renderHourlyChart(state.forecast.hourly);
      });
    });

    document.getElementById("btn-copy-wa").addEventListener("click", async () => {
      if (!state.forecast) return;
      try {
        await navigator.clipboard.writeText(state.forecast.whatsapp_text);
        showToast(I18N[state.lang].copiedOk);
      } catch (_e) {
        showToast(state.forecast.whatsapp_text.slice(0, 80));
      }
    });

    document.getElementById("btn-refresh").addEventListener("click", async () => {
      if (state.staticSnap) {
        showToast("Snapshot v5_v3 en Vercel (corre python app/main.py en local para GFS en vivo)");
        return;
      }
      const btn = document.getElementById("btn-refresh");
      btn.disabled = true;
      try {
        const resp = await fetch("/api/refresh", { method: "POST" });
        if (!resp.ok) throw new Error("refresh error");
        await loadBootstrap();
        showToast(I18N[state.lang].refreshedOk);
      } catch (_e) {
        showToast(I18N[state.lang].refreshErr);
      } finally {
        btn.disabled = false;
      }
    });

    window.addEventListener("online", () => updateConnectionBadge(false));
    window.addEventListener("offline", () => updateConnectionBadge(true));

    // PWA Install Prompt
    window.addEventListener("beforeinstallprompt", (e) => {
      e.preventDefault();
      state.deferredPrompt = e;
      document.getElementById("btn-install").classList.remove("hidden");
    });

    document.getElementById("btn-install").addEventListener("click", async () => {
      if (!state.deferredPrompt) return;
      state.deferredPrompt.prompt();
      await state.deferredPrompt.userChoice;
      state.deferredPrompt = null;
      document.getElementById("btn-install").classList.add("hidden");
    });
  }

  // Register Service Worker
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  }

  wireEvents();
  applyLanguageUI();
  loadBootstrap();
})();
