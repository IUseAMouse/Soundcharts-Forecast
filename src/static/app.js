/* Shared behaviour: request errors and charts. */

// By default HTMX silently drops error responses and network failures, which looks like
// an application that does not answer. Show both where the result was expected.
document.addEventListener('htmx:beforeSwap', function (event) {
    if (event.detail.xhr.status >= 400 && !event.detail.xhr.getResponseHeader('HX-Redirect')) {
        event.detail.shouldSwap = true;
        event.detail.isError = false;
    }
});
document.addEventListener('htmx:sendError', function (event) {
    var box = document.createElement('div');
    box.className = 'bg-red-500/10 border border-red-500/30 rounded-xl p-6 text-red-400';
    box.textContent = "L'application ne répond plus. Vérifiez qu'elle tourne toujours dans le terminal, puis réessayez.";
    event.detail.target.replaceChildren(box);
});

var COLORS = {
    ink: '#efefef', muted: '#9c9c9c', grid: '#303030', axis: '#474747',
    main: '#338ced', baseline: '#e76624', band80: 'rgba(51, 140, 237, 0.18)', band50: 'rgba(51, 140, 237, 0.32)'
};
var charts = {};

function formatValue(value) {
    return value.toLocaleString('fr-FR', { maximumFractionDigits: Math.abs(value) < 100 ? 1 : 0 });
}

function points(dates, values) {
    return dates.map(function (date, i) { return { x: date, y: values[i] }; });
}

function drawChart(canvas, config) {
    if (charts[canvas.id]) charts[canvas.id].destroy();
    charts[canvas.id] = new Chart(canvas, config);
    return charts[canvas.id];
}

function chartOptions(compact) {
    return {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        interaction: { intersect: false, mode: 'index' },
        plugins: {
            legend: { display: false },
            tooltip: { callbacks: { label: function (item) { return formatValue(item.parsed.y) + '  ' + item.dataset.label; } } }
        },
        scales: {
            x: {
                type: 'time',
                time: { tooltipFormat: 'dd/MM/yyyy', minUnit: 'day', displayFormats: { day: 'dd/MM', week: 'dd/MM', month: 'MM/yyyy', quarter: 'MM/yyyy', year: 'yyyy' } },
                grid: { display: false },
                border: { color: COLORS.axis },
                ticks: { color: COLORS.muted, maxRotation: 0, autoSkipPadding: 24, maxTicksLimit: compact ? 4 : 10 }
            },
            y: {
                grid: { color: COLORS.grid },
                border: { display: false },
                ticks: { color: COLORS.muted, maxTicksLimit: compact ? 4 : 7, callback: formatValue }
            }
        }
    };
}

/* One small chart per metric: their scales are too different to share an axis. */
function drawHistory(metrics) {
    metrics.forEach(function (metric) {
        drawChart(document.getElementById('history-' + metric.column), {
            type: 'line',
            data: { datasets: [{
                label: metric.label, data: points(metric.dates, metric.values),
                borderColor: COLORS.main, borderWidth: 2, pointRadius: metric.values.length < 30 ? 2 : 0
            }] },
            options: chartOptions(true)
        });
    });
}

/* Vertical rules for the releases, and for the day the forecast starts. */
function markersPlugin(events, origin) {
    return {
        id: 'markers',
        beforeDatasetsDraw: function (chart) {
            var ctx = chart.ctx, area = chart.chartArea, scale = chart.scales.x;
            function rule(date, color, dash) {
                var x = scale.getPixelForValue(+new Date(date + 'T00:00'));
                if (x < area.left || x > area.right) return;
                ctx.save();
                ctx.strokeStyle = color; ctx.lineWidth = 1; ctx.setLineDash(dash);
                ctx.beginPath(); ctx.moveTo(x, area.top); ctx.lineTo(x, area.bottom); ctx.stroke();
                ctx.restore();
            }
            events.forEach(function (event) { rule(event.date, '#5a5a5a', [2, 3]); });
            rule(origin, COLORS.muted, []);
        }
    };
}

function drawForecast(data) {
    var f = data.forecast;
    function band(label, values, fill, color) {
        return { label: label, data: points(f.dates, values), borderWidth: 0, pointRadius: 0, pointHoverRadius: 0, fill: fill, backgroundColor: color };
    }
    var datasets = [
        band('bas 80 %', f.q10, false), band('haut 80 %', f.q90, '-1', COLORS.band80),
        band('bas 50 %', f.q25, false), band('haut 50 %', f.q75, '-1', COLORS.band50),
        { label: 'observé', data: points(data.history.dates, data.history.values), borderColor: COLORS.ink, borderWidth: 2, pointRadius: 0 },
        { label: 'prévision médiane', data: points(f.dates, f.median), borderColor: COLORS.main, borderWidth: 2, pointRadius: 0 }
    ];
    if (data.baseline) {
        datasets.push({ label: 'sans covariables', data: points(f.dates, data.baseline), borderColor: COLORS.baseline, borderWidth: 2, borderDash: [6, 4], pointRadius: 0 });
    }

    var options = chartOptions(false);
    // The series do not share their dates: line them up by day, not by index.
    options.interaction = { intersect: false, mode: 'nearest', axis: 'x' };
    options.plugins.tooltip.callbacks.afterBody = function (items) {
        var day = items.length ? items[0].raw.x : null;
        return data.events.filter(function (event) { return event.date === day; }).map(function (event) { return event.label; });
    };
    var chart = drawChart(document.getElementById('forecast-chart'), {
        type: 'line', data: { datasets: datasets }, options: options, plugins: [markersPlugin(data.events, data.origin)]
    });

    var end = f.dates[f.dates.length - 1];
    var zoom = new Date(data.origin + 'T00:00');
    zoom.setDate(zoom.getDate() - Math.max(90, 2 * data.horizon));
    return function (whole) {
        var contextStart = new Date(data.context_start + 'T00:00');
        chart.options.scales.x.min = +(whole || zoom < contextStart ? contextStart : zoom);
        chart.options.scales.x.max = +new Date(end + 'T00:00');
        chart.update();
    };
}
