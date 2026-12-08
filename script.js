const switches = document.querySelectorAll('.timeline-switch button');
switches.forEach(button => {
  button.addEventListener('click', () => {
    switches.forEach(item => {
      const active = item === button;
      item.setAttribute('aria-pressed', String(active));
      document.getElementById(item.dataset.panel).hidden = !active;
    });
  });
});
