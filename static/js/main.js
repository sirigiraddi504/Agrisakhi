// Agri Sakhi - small UX enhancements

document.addEventListener("DOMContentLoaded", function () {
  // Auto-dismiss alerts after 6 seconds
  document.querySelectorAll(".alert").forEach(function (alertEl) {
    setTimeout(function () {
      const alert = bootstrap.Alert.getOrCreateInstance(alertEl);
      alert.close();
    }, 6000);
  });
});
