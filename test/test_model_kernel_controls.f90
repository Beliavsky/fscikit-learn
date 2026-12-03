program test_model_kernel_controls
  use sklearn,only:dp,svc,svr,nu_svr,one_class_svm,kernel_pca
  use sklearn_common,only:require
  implicit none
  type(svc)::classifier
  type(svr)::regressor
  type(nu_svr)::nu_regressor
  type(one_class_svm)::outlier
  type(kernel_pca)::embedding
  real(dp)::x(4,2),target(4)
  real(dp),allocatable::z(:,:),pred(:)
  integer::labels(4)
  integer,allocatable::classes(:)
  x(:,1)=[-1._dp,1._dp,-2._dp,2._dp];x(:,2)=[1._dp,-1._dp,1._dp,-1._dp]
  labels=[0,1,0,1];target=real(labels,dp)
  classifier%kernel='poly';classifier%degree=0
  call classifier%fit(x,labels);classes=classifier%predict(x)
  call require(all(classes==classes(1)),'SVC retains estimator degree-zero control')
  regressor%kernel='poly';regressor%degree=0
  call regressor%fit(x,target);pred=regressor%predict(x)
  call require(all(abs(pred-pred(1))<1.e-14_dp),'SVR retains integer degree zero')
  nu_regressor%kernel='poly';nu_regressor%degree=0
  call nu_regressor%fit(x,target);pred=nu_regressor%predict(x)
  call require(all(abs(pred-pred(1))<1.e-14_dp),'NuSVR retains integer degree zero')
  outlier%kernel='poly';outlier%degree=0
  call outlier%fit(x);classes=outlier%predict(x)
  call require(all(classes==classes(1)),'OneClassSVM retains integer degree zero')
  embedding%kernel='poly';embedding%degree=0;embedding%n_components=2
  z=embedding%fit_transform(x)
  call require(all(z==0),'KernelPCA dispatch supports degree zero')
  print *, 'Estimator and public-function kernel controls remain distinct'
end program
