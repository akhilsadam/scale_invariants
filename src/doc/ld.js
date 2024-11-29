const modeToggle = document.getElementById("toggle-input");
var style = getComputedStyle(document.body)
const pl = style.getPropertyValue('--light-primary');
const pd = style.getPropertyValue('--dark-primary');
const sl = style.getPropertyValue('--light-secondary');
const sd = style.getPropertyValue('--dark-secondary');
const hd = style.getPropertyValue('--haiiro-d');
const hl = style.getPropertyValue('--haiiro-l');


const setElementStyle = (element, styles) => {
  Object.assign(element.style, styles);
};

// Event listeners

modeToggle.addEventListener("click", (event) => {
  if (modeToggle.checked) {
    setElementStyle(document.body, {
      backgroundColor: pd,
      color: pl,
    });
    document.documentElement.style.setProperty('--haiiro-ld', hd);
    let el = Array.from(document.getElementsByTagName("a"));
    el.forEach((item) => {
      item.classList.add("dark-link");
      item.classList.remove("light-link");
    });
  } else {
    setElementStyle(document.body, {
      backgroundColor: sd,
      color: sl,
    });
    document.documentElement.style.setProperty('--haiiro-ld', hl);
    let el = Array.from(document.getElementsByTagName("a"));
    el.forEach((item) => {
      item.classList.add("light-link");
      item.classList.remove("dark-link");
    });
  }
});
