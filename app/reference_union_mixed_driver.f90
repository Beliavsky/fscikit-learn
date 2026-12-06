program reference_union_mixed_driver
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_matrix,csr_from_arrays,csr_from_dense
  use sklearn_function_transformer,only:function_transformer
  use sklearn_feature_composition,only:feature_union,transformer_branch,composition_matrix
  use sklearn_preprocessing,only:standard_scaler,maxabs_scaler,robust_scaler,quantile_transformer,simple_imputer,missing_indicator
  use sklearn_feature_selection,only:variance_threshold
  use sklearn_decomposition,only:pca,truncated_svd
  implicit none
  type(feature_union)::model
  type(composition_matrix)::train,query
  type(csr_matrix)::x,q
  real(dp),allocatable::xd(:,:),qd(:,:),data(:)
  integer,allocatable::ptr(:),col(:)
  integer::n,p,m,nz,nq,input_storage,layout,branches(3),weight_mode,operation,ios,i,calls(2)
  real(dp),parameter::weights(3)=[0._dp,-2._dp,.5_dp]
  do
    read(*,*,iostat=ios)n,p,m,nz,nq,input_storage,layout,branches,weight_mode,operation
    if(ios<0)exit
    if(ios/=0)error stop 'invalid mixed union header'
    allocate(ptr(n+1),col(nz),data(nz));read(*,*)ptr;read(*,*)col;read(*,*)data
    x=csr_from_arrays(n,p,ptr,col,data);deallocate(ptr,col,data)
    allocate(ptr(m+1),col(nq),data(nq));read(*,*)ptr;read(*,*)col;read(*,*)data
    q=csr_from_arrays(m,p,ptr,col,data);deallocate(ptr,col,data)
    xd=x%to_dense();qd=q%to_dense();model=feature_union();calls=0
    allocate(model%transformer_list(3))
    do i=1,3
      call setup(model%transformer_list(i),branches(i),achar(iachar('a')+i-1))
      if(weight_mode==1)model%transformer_list(i)%weight=weights(i)
    end do
    if(operation==1.or.operation==3)then
      if(input_storage==0)then
        call model%fit(xd)
      else
        call model%fit(x)
      end if
    else
      if(input_storage==0)then
        train=model%fit_transform_mixed(xd)
      else
        train=model%fit_transform_mixed(x)
      end if
    end if
    if(operation/=2)then
      if((input_storage==0.and.operation/=3).or.(input_storage==1.and.operation==3))then
        query=model%transform_mixed(qd)
      else
        query=model%transform_mixed(q)
      end if
    end if
    write(*,'(*(i0,1x))')model%n_features_in_,model%n_features_out_,calls
    if(operation==0.or.operation==2)call emit(train)
    if(operation/=2)call emit(query)
  end do
contains
  recursive subroutine setup(branch,code,name)
    type(transformer_branch),intent(out)::branch
    integer,intent(in)::code
    character(*),intent(in)::name
    type(function_transformer)::f
    type(feature_union)::inner
    type(standard_scaler)::standard
    type(maxabs_scaler)::maxabs
    type(robust_scaler)::robust
    type(quantile_transformer)::quantile
    type(simple_imputer)::imputer
    type(variance_threshold)::selector
    type(missing_indicator)::indicator
    type(pca)::principal
    type(truncated_svd)::svd
    branch%name=name
    select case(code)
    case(0)
      branch%action='drop'
    case(1)
      branch%action='passthrough'
    case(2,3)
      f%check_inverse=.false.;f%feature_names_out='one-to-one'
      if(code==2)then
        f%func=>dense_dense;f%func_csr_to_dense=>sparse_dense
      else
        f%func_dense_to_csr=>dense_sparse;f%func_csr=>sparse_sparse
      end if
      allocate(branch%model,source=f)
    case(4)
      standard%with_mean=.false.;allocate(branch%model,source=standard)
    case(5)
      allocate(branch%model,source=maxabs)
    case(6)
      robust%with_centering=.false.;allocate(branch%model,source=robust)
    case(7)
      quantile%n_quantiles=5;quantile%subsample=1000;quantile%random_state=17
      allocate(branch%model,source=quantile)
    case(8)
      allocate(branch%model,source=selector)
    case(9)
      allocate(branch%model,source=imputer)
    case(10)
      indicator%features='all';allocate(branch%model,source=indicator)
    case(11)
      principal%n_components=2;principal%svd_solver='covariance_eigh';allocate(branch%model,source=principal)
    case(12)
      svd%n_components=2;svd%algorithm='randomized';svd%random_state=17;allocate(branch%model,source=svd)
    case(13)
      allocate(inner%transformer_list(2))
      call setup(inner%transformer_list(1),3,'sparse');call setup(inner%transformer_list(2),1,'original')
      allocate(branch%model,source=inner)
    end select
  end subroutine
  function dense_dense(a)result(b)
    real(dp),intent(in)::a(:,:)
    real(dp),allocatable::b(:,:)
    b=2*a;calls(1)=calls(1)+1
  end function
  function sparse_dense(a)result(b)
    type(csr_matrix),intent(in)::a
    real(dp),allocatable::b(:,:)
    b=2*a%to_dense();calls(1)=calls(1)+1
  end function
  function dense_sparse(a)result(b)
    real(dp),intent(in)::a(:,:)
    type(csr_matrix)::b
    integer::row,first,last,k,used
    integer,allocatable::indices(:),pointers(:)
    real(dp),allocatable::values(:)
    b=csr_from_dense(3*a,store_zeros=layout==1)
    if(layout==1)then
      do row=1,b%n_rows
        first=b%indptr(row);last=b%indptr(row+1)-1
        b%indices(first:last)=b%indices(last:first:-1);b%data(first:last)=b%data(last:first:-1)
      end do
    else if(layout==2)then
      allocate(indices(2*b%nnz()),values(2*b%nnz()),pointers(b%n_rows+1));used=0;pointers(1)=1
      do row=1,b%n_rows
        do k=b%indptr(row+1)-1,b%indptr(row),-1
          indices(used+1:used+2)=b%indices(k);values(used+1:used+2)=b%data(k)/2;used=used+2
        end do
        pointers(row+1)=used+1
      end do
      b=csr_from_arrays(b%n_rows,b%n_cols,pointers,indices,values)
    end if
    calls(2)=calls(2)+1
  end function
  function sparse_sparse(a)result(b)
    type(csr_matrix),intent(in)::a
    type(csr_matrix)::b
    b=a;b%data=3*b%data;calls(2)=calls(2)+1
  end function
  subroutine emit(value)
    type(composition_matrix),intent(in)::value
    if(value%is_sparse())then
      write(*,'(*(i0,1x))')1,value%n_rows(),value%n_cols(),value%sparse%nnz()
      write(*,'(*(i0,1x))')value%sparse%indptr
      write(*,'(*(i0,1x))')value%sparse%indices
      write(*,'(*(es25.17e3,1x))')value%sparse%data
    else
      write(*,'(*(i0,1x))')0,value%n_rows(),value%n_cols(),-1
      write(*,'(a)')'';write(*,'(a)')''
      write(*,'(*(es25.17e3,1x))')reshape(transpose(value%dense),[size(value%dense)])
    end if
  end subroutine
end program
