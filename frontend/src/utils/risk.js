// A model is never certain: 0.99999 is shown as ">99.9%", not as "100%".
export const formatRisk = (score) => {
  if (score > 0.9995) return '>99.9%';
  if (score > 0 && score < 0.001) return '<0.1%';
  return `${(score * 100).toFixed(1)}%`;
};
