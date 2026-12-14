program reference_ridge_cv_economy
  use sklearn_common,only:dp
  use sklearn_model_selection,only:ridge_cv
  implicit none
  type(ridge_cv)::model
  real(dp),allocatable::x(:,:),y(:),w(:),q(:,:),alphas(:),prediction(:)
  character(32),parameter::scorers(0:3)=[character(32)::'auto','r2','neg_mean_squared_error','neg_mean_absolute_error']
  integer::n,p,m,a,intercept,weights,scoring,i
  read(*,*)n,p,m,a,intercept,weights,scoring
  allocate(x(n,p),y(n),w(n),q(m,p),alphas(a))
  read(*,*)alphas
  do i=1,n;read(*,*)x(i,:);end do
  read(*,*)y;read(*,*)w
  do i=1,m;read(*,*)q(i,:);end do
  model%alphas=alphas;model%fit_intercept=intercept==1;model%gcv_mode='svd'
  model%store_cv_results=.true.;model%scoring=scorers(scoring)
  select case(weights)
  case(0);call model%fit(x,y)
  case(1);call model%fit(x,y,w)
  case(2);call model%fit(x,y,w(1))
  end select
  call emit('coef',reshape(model%coef_,[1,size(model%coef_)]))
  call emit('intercept',reshape([model%intercept_],[1,1]))
  call emit('alpha',reshape([model%alpha_],[1,1]))
  call emit('best_score',reshape([model%best_score_],[1,1]))
  call emit('scores',reshape(model%cv_scores_,[1,size(model%cv_scores_)]))
  call emit('results',model%cv_results_)
  prediction=model%predict(x);call emit('train',reshape(prediction,[size(prediction),1]))
  prediction=model%predict(q);call emit('query',reshape(prediction,[size(prediction),1]))
  call emit('metadata',reshape(real([model%n_features_in_,model%n_targets_,merge(1,0,model%solver_=='svd')],dp),[1,3]))
contains
  subroutine emit(field,a)
    character(*),intent(in)::field
    real(dp),intent(in)::a(:,:)
    print *,field,size(a,1),size(a,2)
    write(*,'(*(ES26.17E3,1X))')reshape(a,[size(a)])
  end subroutine
end program
