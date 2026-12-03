program reference_dummy_sparse_driver
  use sklearn_dummy,only:dummy_classifier,dummy_probability
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_common,only:dp
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  implicit none
  type(dummy_classifier)::model,copy
  type(dummy_probability),allocatable::prob(:)
  type(csr_matrix)::target,truth,xs,querys,pred
  real(dp),allocatable::x(:,:),query(:,:),w(:),qw(:),tdense(:,:)
  integer,allocatable::constants(:),labels(:,:),vector(:)
  integer::ident,p,m,storage,strategy,seed,weight_mode,score_mode,ios,j
  real(dp)::score
  character(16),parameter::strategies(*)=[character(16)::'prior','most_frequent','stratified','uniform','constant']
  do
    read(*,*,iostat=ios)ident,p,m,storage,strategy,seed,weight_mode,score_mode
    if(ios/=0)exit
    model=dummy_classifier()
    call read_csr(target);call read_csr(truth)
    allocate(x(target%n_rows,p),query(m,mod(p+1,3)),w(target%n_rows),qw(m),constants(target%n_cols))
    x=ieee_value(0._dp,ieee_quiet_nan);query=ieee_value(0._dp,ieee_quiet_nan)
    read(*,*)w;read(*,*)qw;read(*,*)constants
    model%strategy=strategies(strategy);model%random_state=seed;model%constant_values=constants
    if(storage==1)then
      xs=csr_from_dense(x);querys=csr_from_dense(query)
      select case(weight_mode)
      case(0);call model%fit(xs,target)
      case(1);call model%fit(xs,target,w)
      case(2);call model%fit(xs,target,w(1))
      end select
    else
      select case(weight_mode)
      case(0);call model%fit(x,target)
      case(1);call model%fit(x,target,w)
      case(2);call model%fit(x,target,w(1))
      end select
    end if
    copy=model
    print *, 'case',ident
    print *, 'meta',model%n_outputs_,model%n_features_in_,merge(1,0,model%sparse_output_),model%n_classes_multi_
    if(storage==1)then
      prob=model%predict_proba_multi(querys);pred=model%predict_csr(querys);labels=model%predict_multi(querys)
      if(model%n_outputs_==1)vector=model%predict(querys)
    else
      prob=model%predict_proba_multi(query);pred=model%predict_csr(query);labels=model%predict_multi(query)
      if(model%n_outputs_==1)vector=model%predict(query)
    end if
    do j=1,model%n_outputs_
      print *, 'classes',model%distributions_(j)%classes
      print *, 'prior',model%distributions_(j)%prior
      print *, 'proba',prob(j)%values
    end do
    print *, 'pred',labels
    if(model%n_outputs_==1)print *, 'vector',vector
    call emit_csr('csr',pred)
    if(score_mode>0)then
      if(storage==1)then
        if(score_mode==1)then
          score=model%score(querys,truth,qw)
        else
          tdense=truth%to_dense();score=model%score(querys,int(tdense),qw)
        end if
      else
        if(score_mode==1)then
          score=model%score(query,truth,qw)
        else
          tdense=truth%to_dense();score=model%score(query,int(tdense),qw)
        end if
      end if
      print *, 'score',score
    end if
    model=dummy_classifier();call model%fit(x,spread(1,1,size(x,1)))
    print *, 'refit',merge(1,0,model%sparse_output_),merge(1,0,copy%sparse_output_)
    if(storage==1)then
      pred=copy%predict_csr(querys)
    else
      pred=copy%predict_csr(query)
    end if
    call emit_csr('copy',pred);call emit_csr('input',target)
    deallocate(x,query,w,qw,constants)
  end do
contains
  subroutine read_csr(y)
    type(csr_matrix),intent(out)::y
    integer::nnz
    read(*,*)y%n_rows,y%n_cols,nnz
    allocate(y%indptr(y%n_rows+1),y%indices(nnz),y%data(nnz))
    read(*,*)y%indptr;read(*,*)y%indices;read(*,*)y%data
  end subroutine
  subroutine emit_csr(name,y)
    character(*),intent(in)::name
    type(csr_matrix),intent(in)::y
    print *,name//'_shape',y%n_rows,y%n_cols
    print *,name//'_ptr',y%indptr
    print *,name//'_idx',y%indices
    print *,name//'_data',y%data
  end subroutine
end program
