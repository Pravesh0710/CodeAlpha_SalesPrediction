
window.createSalesChart = function(labels, values) {

    const canvas = document.getElementById("salesChart");

    if (!canvas || !window.Chart || !labels.length) {
        console.error("Sales chart initialization failed.");
        return;
    }

    new Chart(canvas, {
        type: "line",

        data: {
            labels: labels,
            datasets: [{
                label: "Predicted Sales",
                data: values,

                borderColor: "#8BAE91",
                backgroundColor: "rgba(139,174,145,0.10)",

                borderWidth: 2,
                fill: true,
                tension: 0.3,

                pointRadius: 5,
                pointHoverRadius: 7,
                pointBackgroundColor: "#8BAE91",
                pointBorderColor: "#111315"
            }]
        },

        options: {
            responsive: true,
            maintainAspectRatio: false,

            plugins: {
                legend: {
                    display: false
                },
                tooltip: {
                    backgroundColor: "#242A27",
                    titleColor: "#E8E9E5",
                    bodyColor: "#B5C0B7",
                    padding: 12
                }
            },

            scales: {
                x: {
                    grid: { display: false },
                    ticks: { color: "#929994" },
                    border: { display: false }
                },

                y: {
                    beginAtZero: true,
                    grid: { color: "#303635" },
                    ticks: { color: "#929994" },
                    border: { display: false }
                }
            }
        }
    });
};
