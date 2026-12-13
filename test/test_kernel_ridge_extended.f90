program test_kernel_ridge_extended
  use sklearn_common,only:dp,require
  use sklearn_kernel_ridge,only:kernel_ridge
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use sklearn_base_dispatch,only:train_regressor,base_weighted
  use sklearn_voting,only:voting_regressor,voting_estimator
  use,intrinsic::ieee_exceptions
  implicit none
  type(kernel_ridge)::model,saved
  type(voting_regressor)::vote
  type(voting_estimator)::bases(2)
  type(csr_matrix)::sparse,query
  real(dp)::x(3,2),y(3),w(3),targets(3,2),k(2,2),rhs(2)
  real(dp),allocatable::pred(:,:),vector(:),large_y(:)
  integer,allocatable::ptr(:),cols(:)
  real(dp),allocatable::values(:)
  logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
  integer::i,n,p
  x(:,1)=[1._dp,0._dp,1._dp];x(:,2)=[0._dp,1._dp,1._dp]
  y=[1._dp,2._dp,3._dp];w=[1._dp,0._dp,4._dp]
  call model%fit(x,y,w)
  call require(maxval(abs(model%dual_coef_-[-3._dp/14,0._dp,10._dp/7]))<1.e-13_dp,'weighted dual coefficients')
  vector=model%predict(x)
  call require(maxval(abs(vector-[17._dp/14,10._dp/7,37._dp/14]))<1.e-13_dp,'weighted kernel predictions')
  saved=model;targets(:,1)=y;targets(:,2)=2*y;model%alpha_values=[1._dp,2._dp]
  call model%fit(x,targets,w);pred=model%predict_multi(x)
  call require(model%n_targets_==2.and.all(shape(model%dual_coef_multi_)==[3,2]),'multi-target fitted shapes')
  call require(maxval(abs(model%dual_coef_multi_(:,2)-[-2._dp/13,0._dp,32._dp/13]))<1.e-13_dp, &
    'per-target penalties')
  call require(maxval(abs(saved%predict(x)-vector))==0,'model copies own coefficients')
  sparse=csr_from_dense(x);query=sparse
  call model%fit(sparse,targets,w)
  call require(model%sparse_fit_.and..not.allocated(model%x_fit_),'CSR fit keeps sparse training storage')
  call require(maxval(abs(model%predict_multi(query)-pred))<1.e-13_dp,'CSR train/query weighted prediction')
  call require(maxval(abs(model%predict_multi(x)-pred))<1.e-13_dp,'mixed sparse training/dense query')
  call model%fit(x,targets,w)
  call require(maxval(abs(model%predict_multi(query)-pred))<1.e-13_dp,'mixed dense training/sparse query')
  deallocate(model%alpha_values);model%kernel='precomputed';model%alpha=1
  k(1,:)=[2._dp,1._dp];k(2,:)=[99._dp,3._dp];rhs=[1._dp,2._dp]
  call model%fit(k,rhs)
  call require(maxval(abs(model%dual_coef_-[2._dp/11,5._dp/11]))<1.e-13_dp,'upper-triangle positive solve')
  call require(k(2,1)==99.and.all(model%x_fit_==k),'precomputed caller matrix preserved')
  call require(maxval(abs(model%predict(k)-[9._dp/11,213._dp/11]))<1.e-12_dp,'prediction uses full precomputed matrix')
  model%alpha=0;call model%fit(spread([1._dp,1._dp,1._dp],2,3),y)
  call require(model%used_lstsq_,'shared singular penalty selects least squares')
  call require(maxval(abs(model%dual_coef_-2._dp/3))<1.e-12_dp,'minimum-norm constant-kernel solution')
  ! Rounded sqrt(v)**2 is below v. Division would accept a tiny positive
  ! second pivot; the source upper-Cholesky reciprocal update rejects it.
  k=0.967099885656880209_dp;rhs=[1._dp,3._dp]
  call model%fit(k,rhs)
  call require(model%used_lstsq_,'rounded duplicate kernel selects least squares')
  call require(maxval(abs(model%dual_coef_-1._dp/k(1,1)))<1.e-12_dp,'rounded duplicate minimum-norm dual')
  model%kernel='linear';model%alpha=1
  call model%fit(x,y,0._dp)
  call require(all(model%dual_coef_==0),'scalar zero weight')
  call model%fit(x,y,1.75_dp);saved=model
  call model%fit(x,y,spread(1.75_dp,1,3))
  call require(maxval(abs(saved%dual_coef_-model%dual_coef_))==0,'scalar/vector weight broadcasting')
  call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call model%fit(x,y,w);vector=model%predict(x)
  call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
  call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'kernel ridge IEEE state preservation')
  call require(base_weighted(model),'kernel ridge ensemble weight capability')
  call train_regressor(model,x,y,w)
  call require(maxval(abs(model%dual_coef_-[-3._dp/14,0._dp,10._dp/7]))<1.e-13_dp,'weighted ensemble dispatch')
  bases(1)%name='alpha_one';bases(2)%name='alpha_two'
  allocate(bases(1)%estimator,source=model)
  model%alpha=2
  allocate(bases(2)%estimator,source=model)
  vote%weights=[1._dp,2._dp]
  call vote%fit(x,y,bases,sample_weight=w)
  call model%fit(x,y,w)
  call require(maxval(abs(vote%predict(x)-(vector+2*model%predict(x))/3))<1.e-13_dp, &
    'voting forwards sample weights to both kernel ridge members')
  n=8;p=2097152;allocate(ptr(n+1),cols(n),values(n),large_y(n))
  ptr=[(i,i=1,n+1)];cols=[(i*10000,i=1,n)];values=1;large_y=[(real(i,dp),i=1,n)]
  sparse=csr_from_arrays(n,p,ptr,cols,values);model%alpha=.5_dp
  call model%fit(sparse,large_y)
  call require(maxval(abs(model%dual_coef_-large_y/1.5_dp))<1.e-13_dp,'wide one-hot sparse analytic solution')
  call require(model%n_features_in_==p.and..not.allocated(model%x_fit_),'wide CSR avoids full dense feature storage')
  call check_ill_conditioned_multi_prediction()
  print *,'Extended KernelRidge passed; avoided a 128 MiB dense feature matrix'
contains
  subroutine check_ill_conditioned_multi_prediction()
    ! sklearn 1.6.1 / SciPy 1.15.3 reference: duplicate polynomial training
    ! rows accepted by upper Cholesky. Huge cancelling coefficients expose
    ! triangular block boundaries and the prediction accumulation order.
    type(kernel_ridge)::reg
    type(csr_matrix)::query
    real(dp)::features(13,3),targets(13,3),queries(3,3),expected(3,3)
    real(dp),allocatable::actual(:,:)
    features=reshape([ &
      5.43947391132694524e-01_dp, 5.43947391132694524e-01_dp, 7.24031579963894223e-01_dp, &
      2.83593253451235872e-01_dp, 1.06274750631051629e+00_dp, -1.32844940581859694e+00_dp, &
      1.05877395292932142e+00_dp, 6.87998228549585478e-01_dp, 1.66441315317376382e+00_dp, &
      2.21090331036475685e-01_dp, 1.08010659047202747e-02_dp, -5.91781025800676222e-02_dp, &
      1.37792469712648558e+00_dp, 1.40570795681413729e-01_dp, 1.40570795681413729e-01_dp, &
      -1.08894800467593242e-01_dp, -4.60214273352522130e-01_dp, 8.09118016736484980e-01_dp, &
      -1.00946044806828450e-01_dp, -4.28039597514786485e-01_dp, -5.23012608504790144e-01_dp, &
      1.44046603345521906e+00_dp, -1.01422430018801801e+00_dp, 1.73127148286657428e-01_dp, &
      -2.31109272198490034e-01_dp, 3.13593158271462169e-01_dp, -2.15021621201683444e-01_dp, &
      -2.15021621201683444e-01_dp, -3.36300381032031859e-01_dp, 3.43382870884634539e-01_dp, &
      -4.25789730509643749e-01_dp, -1.70890014209960223e-01_dp, -2.54735034325923260e-01_dp, &
      -2.05545288017804251e-01_dp, 5.81673578498763555e-01_dp, 5.10289109532652940e-01_dp, &
      -5.64658838611708958e-01_dp, 2.67666545996201821e-01_dp, -1.70212908355907677e+00_dp],shape(features))
    targets=reshape([ &
      3.57064205130629532e-03_dp, -3.02858749205848710e-01_dp, 8.22033146112829738e-01_dp, &
      -2.05920235240505356e+00_dp, 2.63314736577436648e-01_dp, -1.00105787612893860e+00_dp, &
      -6.25248674880147015e-01_dp, 5.76558835692228877e-01_dp, -2.07073166533388164e+00_dp, &
      -1.22608928168062015e+00_dp, -8.09652322593839013e-01_dp, 6.23207424297661960e-01_dp, &
      -8.64664200630513163e-02_dp, 7.92331390405864866e-01_dp, -3.84078606867457206e-01_dp, &
      6.97483346149968431e-01_dp, 2.14305293393018559e+00_dp, 3.40442494244191873e-01_dp, &
      -3.32480285538129694e-01_dp, -1.45715142289893573e+00_dp, -4.94893849138737851e-01_dp, &
      -2.07624890995724870e-01_dp, -1.72953487801977146e+00_dp, 4.88365240834221725e-01_dp, &
      -3.38795663405922931e-01_dp, -3.28264278188436787e-01_dp, 8.18303054644967887e-01_dp, &
      3.50311222595710153e-02_dp, -5.16366663634598044e-01_dp, 9.51435628255269283e-01_dp, &
      -5.21592904953371073e-01_dp, -2.22466572440076782e-01_dp, -3.12574897696825060e-01_dp, &
      2.19725062982613836e-02_dp, -1.21958391716757222e-01_dp, 4.11827144061040651e-01_dp, &
      -4.20207512394681348e-01_dp, -1.50661872040117739e+00_dp, 6.57371566873025559e-01_dp],shape(targets))
    queries=reshape([ &
      -1.01574556762527801e+00_dp, 5.10321512240610176e-01_dp, 2.18238316059235493e-01_dp, &
      -1.62815900425933946e+00_dp, 3.52508167846364295e-01_dp, -8.03188190117500644e-01_dp, &
      -8.39278678493450281e-01_dp, -6.45517663009013143e-01_dp, -1.46549954687730755e+00_dp],shape(queries))
    expected=reshape([ &
      1.26994273527580148e+01_dp, 1.67768369341400103e-01_dp, 4.79285508385830639e+00_dp, &
      -6.58260813491273300e+00_dp, -6.51475820756556079e-01_dp, -1.24170414876569790e+00_dp, &
      -5.87210428851575994e+00_dp, -8.07867775732479920e-01_dp, -1.85844513570648506e+00_dp],shape(expected))
    reg%alpha=0;reg%kernel='poly';reg%degree=3;reg%gamma=.2_dp;reg%coef0=.7_dp
    call reg%fit(features,targets,1.75_dp)
    call require(.not.reg%used_lstsq_,'source accepts rounded duplicate polynomial Gram')
    query=csr_from_dense(queries);actual=reg%predict_multi(query)
    call require(maxval(abs(actual-expected))<3.e-8_dp,'multi-target Cholesky and fused prediction reductions')
  end subroutine
end program
