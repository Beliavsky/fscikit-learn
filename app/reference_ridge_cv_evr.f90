program reference_ridge_cv_evr
  use sklearn_common,only:dp
  use sklearn_model_selection,only:ridge_cv
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use sklearn_csc,only:csc_matrix,csc_from_dense,csc_from_arrays
  implicit none
  type(ridge_cv)::model
  type(csr_matrix)::rows,queries
  type(csc_matrix)::columns,querycolumns
  real(dp),allocatable::x(:,:),y(:),w(:),q(:,:),alphas(:),prediction(:)
  character(32),parameter::scorers(0:3)=[character(32)::'auto','r2','neg_mean_squared_error','neg_mean_absolute_error']
  integer::n,p,m,a,intercept,weights,scoring,i,storage,gcv
  character(8),parameter::modes(0:2)=[character(8)::'auto','svd','eigen']
  read(*,*)n,p,m,a,intercept,weights,scoring,storage,gcv
  allocate(x(n,p),y(n),w(n),q(m,p),alphas(a))
  read(*,*)alphas
  do i=1,n;read(*,*)x(i,:);end do
  read(*,*)y;read(*,*)w
  do i=1,m;read(*,*)q(i,:);end do
  model%alphas=alphas;model%fit_intercept=intercept==1;model%gcv_mode=modes(gcv)
  model%store_cv_results=.true.;model%scoring=scorers(scoring)
  if(storage==0)then
    select case(weights)
    case(0);call model%fit(x,y)
    case(1);call model%fit(x,y,w)
    case(2);call model%fit(x,y,w(1))
    end select
  else if(storage<=2)then
    rows=encode_csr(x,storage);queries=encode_csr(q,storage)
    select case(weights)
    case(0);call model%fit(rows,y)
    case(1);call model%fit(rows,y,w)
    case(2);call model%fit(rows,y,w(1))
    end select
  else
    columns=encode_csc(x,storage);querycolumns=encode_csc(q,storage)
    select case(weights)
    case(0);call model%fit(columns,y)
    case(1);call model%fit(columns,y,w)
    case(2);call model%fit(columns,y,w(1))
    end select
  end if
  call emit('coef',reshape(model%coef_,[1,size(model%coef_)]))
  call emit('intercept',reshape([model%intercept_],[1,1]))
  call emit('alpha',reshape([model%alpha_],[1,1]))
  call emit('best_score',reshape([model%best_score_],[1,1]))
  call emit('scores',reshape(model%cv_scores_,[1,size(model%cv_scores_)]))
  call emit('results',model%cv_results_)
  if(storage==0)then
    prediction=model%predict(x)
  else if(storage<=2)then
    prediction=model%predict(rows)
  else
    prediction=model%predict(columns)
  end if
  call emit('train',reshape(prediction,[size(prediction),1]))
  if(storage==0)then
    prediction=model%predict(q)
  else if(storage<=2)then
    prediction=model%predict(queries)
  else
    prediction=model%predict(querycolumns)
  end if
  call emit('query',reshape(prediction,[size(prediction),1]))
  call emit('metadata',reshape(real([model%n_features_in_,model%n_targets_,merge(1,2,model%solver_=='svd')],dp),[1,3]))
contains
  function encode_csr(a,storage)result(x)
    real(dp),intent(in)::a(:,:)
    integer,intent(in)::storage
    type(csr_matrix)::x
    integer,allocatable::ptr(:),cols(:)
    real(dp),allocatable::data(:)
    integer::i,j,pos,n,p
    if(storage==1)then
      x=csr_from_dense(a);return
    end if
    n=size(a,1);p=size(a,2);allocate(ptr(n+1),cols(3*n*p),data(3*n*p));pos=1
    do i=1,n
      ptr(i)=pos
      do j=p,1,-1
        cols(pos:pos+2)=j;data(pos:pos+2)=[.25_dp*a(i,j),.75_dp*a(i,j),0._dp];pos=pos+3
      end do
    end do
    ptr(n+1)=pos;x=csr_from_arrays(n,p,ptr,cols,data)
  end function
  function encode_csc(a,storage)result(x)
    use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
    real(dp),intent(in)::a(:,:)
    integer,intent(in)::storage
    type(csc_matrix)::x
    integer,allocatable::ptr(:),rows(:)
    real(dp),allocatable::data(:)
    integer::i,j,pos,n,p
    if(storage==3)then
      x=csc_from_dense(a);return
    end if
    n=size(a,1);p=size(a,2);allocate(ptr(p+1),rows(3*n*p+2),data(3*n*p+2));pos=1
    do j=1,p
      ptr(j)=pos
      do i=n,1,-1
        rows(pos:pos+2)=i;data(pos:pos+2)=[.25_dp*a(i,j),.75_dp*a(i,j),0._dp];pos=pos+3
      end do
    end do
    ptr(p+1)=pos;rows(pos:)=1;data(pos:)=ieee_value(0._dp,ieee_quiet_nan)
    x=csc_from_arrays(n,p,ptr,rows,data)
  end function
  subroutine emit(field,a)
    character(*),intent(in)::field
    real(dp),intent(in)::a(:,:)
    print *,field,size(a,1),size(a,2)
    write(*,'(*(ES26.17E3,1X))')reshape(a,[size(a)])
  end subroutine
end program
