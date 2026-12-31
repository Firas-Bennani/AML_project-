import api from './axiosClient';

export const getAgent = () => api.get('/agent').then((res) => res.data);

export const startInvestigation = (alertId) =>
  api.post(`/alerts/${alertId}/investigations`).then((res) => res.data);

export const getLatestInvestigation = (alertId) =>
  api.get(`/alerts/${alertId}/investigations/latest`).then((res) => res.data);
