"""Keep predictive fit guards active while LIME initializes one owned scaler.

This is a single-threaded worker guard, not a security sandbox. It relies on
LIME 0.2.0.1's direct call from LimeTabularExplainer.__init__.
"""
import inspect

class ScopedFitGuard:
 def __init__(self, classes, scaler_class, explainer_class, reference):
  self.classes = tuple(dict.fromkeys((*classes, scaler_class)))
  self.scaler_class, self.init_code, self.reference = scaler_class, explainer_class.__init__.__code__, reference
  self.saved = []
  self.allowed = None
  self.inside_fit = False
  self.used = False
 def __enter__(self):
  def blocked(*args, **kwargs):
   raise RuntimeError('fit forbidden during registry verification')
  try:
   for cls in self.classes:
    for name in ('fit', 'partial_fit', 'fit_transform', 'fit_predict'):
     if not hasattr(cls, name): continue
     original = getattr(cls, name)
     own = name in cls.__dict__
     self.saved.append((cls, name, own, cls.__dict__.get(name)))
     replacement = blocked
     if cls is self.scaler_class and name == 'fit':
      def fit(obj, X, *args, _original=original, **kwargs):
       frame = inspect.currentframe().f_back
       owner = frame.f_locals.get('self') if frame and frame.f_code is self.init_code else None
       if (self.used or owner is None or getattr(owner, 'scaler', None) is not obj
           or X is not self.reference or frame.f_locals.get('training_data') is not self.reference
           or hasattr(obj, 'n_samples_seen_')):
        return blocked()
       self.used = True; self.allowed = obj; self.inside_fit = True
       try: return _original(obj, X, *args, **kwargs)
       finally: self.inside_fit = False
      replacement = fit
     elif cls is self.scaler_class and name == 'partial_fit':
      def partial_fit(obj, *args, _original=original, **kwargs):
       if not self.inside_fit or obj is not self.allowed: return blocked()
       return _original(obj, *args, **kwargs)
      replacement = partial_fit
     setattr(cls, name, replacement)
   return self
  except BaseException:
   self.__exit__(None, None, None)
   raise
 def __exit__(self, *args):
  for cls, name, own, value in reversed(self.saved):
   if own: setattr(cls, name, value)
   else: delattr(cls, name)
  self.saved.clear()
  self.allowed = None; self.inside_fit = False
